//! Wave 4 Slice A — live `gfx1201` (R9700) execution backend.
//!
//! Owns the three live pieces the Wave 3 descriptor could not:
//! - [`LoadedKernelTable`] — loads all 16 compiled `gfx1201` HSACO bundles
//!   (`ferrite_kernels::GFX1201_BUNDLES`) and resolves all 26 `HipFunction`
//!   entry points.
//! - [`Gfx1201LiveBackend::upload_weights`] — encoding-aware, chunked
//!   (<= 64 MiB host staging) H2D streaming of every `VramResident` `.rad`
//!   entry into the frozen [`VramArena`], repacked on the fly via
//!   `ferrite_weights::stream_prepared_chunks` (Wave 17 Slice B); the
//!   `CpuMmapOnly` PLE n-gram table (19.07 GiB) stays in host RAM and never
//!   crosses OCuLink.
//! - [`Gfx1201LiveBackend`] — the [`ExecutionBackend`] implementation: one
//!   64 B `StepControlSlot` async H2D per step, the PLE injection vector
//!   H2D, every planned `KernelStep` dispatched through `launch_kernel`
//!   (`kernelParams[i] = &arg`, never a raw device pointer value), a
//!   fail-stop `hipDeviceSynchronize`, and a per-`batch_t` [`AqlTape`]
//!   cache.
//!
//! Wave 8 Slice B adds the WMMA wiring + the AQL tape replay hook:
//! - [`pack_phase_args`] packs the exact 10-argument lists of the Wave 6/7
//!   WMMA MoE pair (`ferrite_wmma_moe_trellis_u4_i8`,
//!   `ferrite_wmma_moe_w4nl_down_i8`) and [`kernel_grid_dims`] carries their
//!   exact grids (the persistent `ferrite_wmma_fp8_gemm_64cu` included).
//! - [`AqlDispatchMode`] + [`Gfx1201LiveBackend::replay_tape_into_ring`]
//!   replay the recorded steady-state tape into an attached
//!   [`AqlRingWriter`] with zero allocations, falling back cleanly to the
//!   HIP stream launch path when no ring is attached.
//!
//! Wave 9 Slice C closes the single-step decode loop end to end:
//! - [`Gfx1201LiveBackend::inject_token_embeddings_h2d`] stages each
//!   active token's BF16 embedding row into the pre-allocated
//!   `host_embed_staging` buffer (branch 0 = embedding, branches 1..3
//!   zeroed per the Qwen4 Hyper-Connections init) and crosses OCuLink in
//!   one H2D into the frozen `hc_stream_4x2048` plane.
//! - [`Gfx1201LiveBackend::readback_argmax_tokens`] reads back ONLY the
//!   LM head stage-1 partials (`batch_tokens * n_chunks * 4` bytes per
//!   plane, `n_chunks = vocab_size.div_ceil(32)` = 7,753 — ~62 KiB per
//!   token instead of the 969 KiB full logits row) from the frozen
//!   `lm_head_logits` / `lm_head_ids` scratch planes, then
//!   [`reduce_lm_head_partials`] picks the argmax on the host (NaN /
//!   out-of-range partials skipped, strict `>` in ascending chunk order so
//!   exact ties resolve to the lowest vocab id).
//! - [`Gfx1201LiveBackend::execute_decode_step_with_embeddings`] runs the
//!   full sequence embed H2D -> 212-launch `r9700_fast` tape -> partial
//!   D2H -> stage-2 reduce, with `0` steady-state VRAM allocations (all
//!   host buffers and device planes are startup carves).
//!
//! Wave 10 Slice A extends the manifest with the dense trunk bundle
//! (`ferrite_dense_trunk.hip`: `ferrite_dense_i8_proj_bf16`,
//! `ferrite_shexp_i8_gate_up_silu_had`, `ferrite_dense_bf16_proj` — 8-wave
//! zero-spill projections for the live `.rad` trunk census); their blocks
//! are 256 in [`kernel_block_threads`] like the LM head.
//!
//! Wave 11 Slice C wires the 64-CU launch geometries: the fused router
//! launches 512 threads (16 waves per token, dual-expert ILP), QSA decode
//! launches 128 (4-wave split blocks spreading 64 waves across the 64 CUs
//! at T = 1), and the trellis gate_up launches `[inter_dim / 64, T * 8, 1]`
//! = 64 workgroups at T = 1.
//!
//! Wave 15 Slice A adds ROCm 10.1 HIP Graph capture/replay: with
//! `set_hip_graph_enabled(true)`, [`Gfx1201LiveBackend::execute_step`]
//! captures the 208-launch GPU chain per batch width into one
//! [`HipGraphExecGuard`] (`hipStreamBeginCapture` -> `hipStreamEndCapture`
//! -> `hipGraphInstantiate`) and replays it with ONE `hipGraphLaunch`
//! instead of 208 `hipModuleLaunchKernel` calls. The per-step control
//! block and PLE injection H2D stay OUTSIDE the graph, so replays read
//! updated VRAM control/PLE values without recapturing.
//!
//! Invariants (AGENTS.md §1–2): the arena is carved and frozen at startup,
//! so steady state does `0` `hipMalloc` — [`AllocationCounters`] rejects
//! later ones with [`HalError::SteadyStateAlloc`]. A failed device
//! synchronize marks every RAII guard faulted, so `Drop` skips the release
//! call (ROCm 10.1 teardown UAF/hang policy). No HTTP/JSON deps (ADR 0001).
//!
//! The tests are CPU-only: a fake `libamdhip64` shim compiled in `$TMPDIR`
//! (serialized by a local `FAKE_LIVE_LOCK` mutex) stands in for the HIP
//! runtime — no real GPU is ever touched.

use std::cell::{Cell, UnsafeCell};
use std::collections::HashMap;
use std::ffi::{CString, c_uint};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ferrite_hal::aql::{AqlTape, HsaKernelDispatchPacket};
use ferrite_hal::aql_code::{
    HiddenArg, HsaKernelMeta, extract_gfx1201_code_object, parse_code_object_kernels,
};
use ferrite_hal::arena::{StepControlSlot, VramSlice};
use ferrite_hal::hip_ffi::{
    FailStop, HipEventGuard, HipFunction, HipGraphExecGuard, HipModuleGuard, HipRuntime,
    HipStreamCaptureMode, HipStreamGuard, PinnedHost, VramBuffer, device_sync_or_fault_stop,
    launch_kernel, select_gfx1201_device,
};
use ferrite_hal::hsa_aql::{
    AqlCompiledStep, AqlRingWriter, Doorbell, HsaAgent, HsaKernelDescriptor, HsaMemoryPool,
    HsaRuntime, OwnedAqlPassTape, OwnedAqlTapeDispatcher, OwnedHsaExecutable, VramArena,
};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_kernels::GFX1201_BUNDLES;
use ferrite_weights::{
    MappingTier, RadContainer, VRAM_ALIGN, WeightUploadPlan, decode_bf16_to_f32,
    stream_prepared_chunks,
};

use crate::dflash2_runner::DF_BLOCK;
use crate::engine::{EngineError, ExecutionBackend};
use crate::forward_plan::{
    DecodeGraphOptions, DecodeGraphPlan, ForwardPlanOptions, KernelStep, PlanPhase,
};
use crate::layer_bindings::{
    ActivationScratchLayout, ExactScratchLayout, EXACT_HC_LOW_RANK,
    EXACT_QSA_PAGE_SLOTS, EXACT_QSA_SELECTED_STRIDE, GDN_CONV_CHANNELS, GDN_CONV_MAX_SPEC,
    GDN_STATE_MIN_HEADS, LORA_DESC_SLOT_BYTES, ModelWeightBindings, QSA_NORM_KV_HEADS,
    QSA_NORM_Q_HEADS, QSA_NORM_TASKS, QSA_ROPE_ROWS, compute_device_layout,
    qsa_fill_selected_pages, qsa_page_mapping, qsa_pages_from_env, rope_cos_at, rope_sin_at,
};
#[cfg(test)]
use crate::layer_bindings::EXACT_QSA_MAX_PAGES;
use crate::model::Qwen4ModelConfig;
use crate::ple_exact::{
    self, PleExact, PleNgramGatherer, PleState, PLE_EMBED_DIM, PLE_HN, PLE_N_EMBD,
};
use crate::scheduler::StepBatch;

/// Native-endian byte view of a POD slice (x86 host == gfx1201).
fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Wave 32B: the exact-trunk HIP Graph policy default — ON unless
/// `FERRITE_NO_HIP_GRAPH=1` opts out (the debug/diagnosis escape hatch; the
/// uncaptured path is the bit-exactness reference for replay).
fn exact_hip_graph_default() -> bool {
    std::env::var("FERRITE_NO_HIP_GRAPH").map(|v| v != "1").unwrap_or(true)
}

/// Wave 88: allow HIP graph capture/replay for wide prefill chunks
/// (`batch_tokens >= 256`) — OFF by default (`FERRITE_WIDE_HIP_GRAPH=1` enables),
/// avoiding ~47 ms capture penalties on mid-prefill chunk widths.
fn wide_hip_graph_default() -> bool {
    std::env::var("FERRITE_WIDE_HIP_GRAPH")
        .map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Wave 58A D1: the spec-restore HIP Graph policy default — ON unless
/// `FERRITE_NO_SPEC_GRAPH=1` opts out (the eager burst stays the bit-exactness
/// reference; the graph wins only the launch-gap class).
fn spec_restore_graph_default() -> bool {
    std::env::var("FERRITE_NO_SPEC_GRAPH").map(|v| v != "1").unwrap_or(true)
}

/// Wave 89: multi-stream `hipGraph` fork/join policy default — OFF (`false`)
/// unless `FERRITE_GRAPH_FORK=1` opts in. Empirically on ROCm 10.1 (`gfx1201`),
/// 50 reused fork/join event pairs inside a captured HIP graph trigger a
/// deterministic +11.4 ms (~2x) multi-queue execution stall on ~50% of
/// captured graphs (e.g., Short pos=0 T=4/6/8 drops 22.86 -> 11.49 ms with
/// `FERRITE_GRAPH_FORK=0`).
fn graph_fork_default() -> bool {
    std::env::var("FERRITE_GRAPH_FORK").map(|v| v == "1").unwrap_or(false)
}

/// Wave 85: opt-in to `graph_fork` at wide prefill `t >= 2048`
/// (`FERRITE_GRAPH_FORK_WIDE=1` enables; default `false` saves ~12.5 ms at T=2048).
fn graph_fork_wide_default() -> bool {
    std::env::var("FERRITE_GRAPH_FORK_WIDE").map(|v| v == "1").unwrap_or(false)
}

/// Wave 85: K-split factor for `ferrite_w85_hc_down_inj_pf2_bal` / `ferrite_w85_hc_down_reduce`.
/// Wave 88 `ferrite_w88_hc_down_inj_pf2_bal_folded` always uses `k_splits = 4`.
#[inline]
fn hc_pf2_ks(t: usize) -> u32 {
    if crate::forward_plan::w88_hc_fold_default() {
        4
    } else if t >= 1536 {
        2
    } else {
        4
    }
}

/// Wave 69A: overlap `restore_spec_state_seqs` onto `aux_stream` — ON unless
/// `FERRITE_RESTORE_OVERLAP=0` opts out.
fn restore_overlap_default() -> bool {
    std::env::var("FERRITE_RESTORE_OVERLAP").map(|v| v != "0").unwrap_or(true)
}

/// Wave 75D: non-blocking `gfx1201` L2/MALL weight prefetching inside HC
/// fused norm/read and MoE kernels — OFF by default until `FERRITE_MALL_PREFETCH=1`.
fn mall_prefetch_default() -> bool {
    std::env::var("FERRITE_MALL_PREFETCH").map(|v| v == "1").unwrap_or(false)
}

/// Wave 75D: persistent single-launch MoE tail (`ferrite_pk_moe_u4_t8` for `T <= 16`)
/// — OFF by default until `FERRITE_PK_MOE=1`.
fn pk_moe_default() -> bool {
    std::env::var("FERRITE_PK_MOE").map(|v| v == "1").unwrap_or(false)
}

/// Wave 79C: 4-wave split-KV exact QSA attention (`ferrite_w79c_attn_qsa_exact_i8_splitkv4`,
/// block 128) — OFF by default until `FERRITE_QSA_SPLITKV4=1` (win at long context where
/// QSA walks 256-512 pages per head).
fn qsa_splitkv4_default() -> bool {
    std::env::var("FERRITE_QSA_SPLITKV4").map(|v| v == "1").unwrap_or(false)
}

/// Wave 81: GQA-8 shared-KV exact causal QSA attention (`ferrite_w81_attn_qsa_exact_gqa8_i8`,
/// block 256, double-buffered 4.1 KiB LDS) — ON by default for wide prefill (`T >= 64`),
/// `FERRITE_QSA_GQA8=0` opts out for A/B.
fn qsa_gqa8_default() -> bool {
    std::env::var("FERRITE_QSA_GQA8").map(|v| v != "0").unwrap_or(true)
}

/// Wave 81 Phase 2: 4-wave BF16-WMMA GQA-8 exact causal QSA attention
/// (`ferrite_w81_attn_qsa_exact_gqa8_wmma_i8`, block 128, 18.9 KiB LDS) — ON by default
/// for `T >= 24`, `FERRITE_QSA_WMMA=0` opts out for A/B.
fn qsa_wmma_default() -> bool {
    std::env::var("FERRITE_QSA_WMMA").map(|v| v != "0").unwrap_or(true)
}

/// Wave 81 Phase 3: zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair kernel with
/// `load_tr_b128` V transpose + wave32 `__ballot` lookahead page dedup
/// (`ferrite_w81_attn_qsa_pair_i8`, block 128, 0 B LDS) — ON by default for `T >= 32`,
/// `FERRITE_QSA_PAIR=0` opts out for A/B.
fn qsa_pair_default() -> bool {
    std::env::var("FERRITE_QSA_PAIR").map(|v| v != "0").unwrap_or(true)
}

/// Wave 83: split-KV zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair decode (`FERRITE_QSA_PAIR_SPLITKV=0` opts out).
fn qsa_pair_splitkv_default() -> bool {
    std::env::var("FERRITE_QSA_PAIR_SPLITKV").map(|v| v != "0").unwrap_or(true)
}

/// Wave 83: split-block 8-chunk QSA top-512 select for `T <= 16` decode (`FERRITE_QSA_SPLIT_SEL=1` opts in;
/// Wave 84 benchmark showed `+0.50 ms` regression at `T=8 @ 52K`, so default `false`).
fn qsa_split_sel_default() -> bool {
    std::env::var("FERRITE_QSA_SPLIT_SEL").map(|v| v == "1").unwrap_or(false)
}

/// Wave 84: 1024-thread LDS-cached QSA top-512 select (`FERRITE_QSA_SELECT_1024 != "0"`, default `true`).
fn qsa_select_1024_default() -> bool {
    std::env::var("FERRITE_QSA_SELECT_1024").map(|v| v != "0").unwrap_or(true)
}

/// Wave 84: PF2/PF3 HC prefill pipeline (`FERRITE_HC_PF2 != "0"`, default `true`).
fn hc_pf2_default() -> bool {
    std::env::var("FERRITE_HC_PF2").map(|v| v != "0").unwrap_or(true)
}

/// Wave 84: Split-bf16 MoE + atomic-down + combined-buffer HC write (`FERRITE_MOE_W84 != "0"`, default `true`).
fn moe_w84_default() -> bool {
    std::env::var("FERRITE_MOE_W84").map(|v| v != "0").unwrap_or(true)
}

/// Wave 86: KV-only Layer-39 pruning on non-final prefill chunks (`FERRITE_KV_ONLY_LAST != "0"`, default `true`).
fn kv_only_last_layer_default() -> bool {
    std::env::var("FERRITE_KV_ONLY_LAST").map(|v| v != "0").unwrap_or(true)
}

/// Wave 87: OutNorm elimination for wide-prefill HC (`FERRITE_HC_NONORM != "0"`, default `true`).
fn hc_nonorm_default() -> bool {
    std::env::var("FERRITE_HC_NONORM").map(|v| v != "0").unwrap_or(true)
}

/// Wave 87: On-GPU stage-2 greedy LM-head argmax fold (`FERRITE_LM_ARGMAX_GPU != "0"`, default `true`).
fn lm_argmax_gpu_default() -> bool {
    std::env::var("FERRITE_LM_ARGMAX_GPU").map(|v| v != "0").unwrap_or(true)
}

/// Wave 88: On-GPU stage-2 top-64 + argmax fold (`FERRITE_LM_TOPK_GPU != "0"`, default `true`).
fn lm_topk_gpu_default() -> bool {
    std::env::var("FERRITE_LM_TOPK_GPU").map(|v| v != "0").unwrap_or(true)
}

/// Wave 80: real Qwen4-35B-A3B QSA top-512 block indexer (`ferrite_qsa_indexer.hip`).
/// Auto-enables whenever the carved QSA pool exceeds 512 pages (`FERRITE_MAX_CONTEXT > 2048`),
/// or when `FERRITE_QSA_INDEXER=1` is set; `FERRITE_QSA_INDEXER=0` disables explicitly.
fn qsa_indexer_default(qsa_pages: usize) -> bool {
    match std::env::var("FERRITE_QSA_INDEXER").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => qsa_pages > EXACT_QSA_SELECTED_STRIDE,
    }
}

/// Wave 75D: map manifest kernel name -> its MALL/L2 prefetch twin when
/// `FERRITE_MALL_PREFETCH=1`.
pub(crate) fn mall_prefetch_kernel(kernel: &str) -> &str {
    match kernel {
        "ferrite_w71_hc_write_bf16_norm_read_fused" => "ferrite_w75_hc_write_bf16_norm_read_fused_pf",
        "ferrite_w71_hc_write_f32_norm_read_fused" => "ferrite_w75_hc_write_f32_norm_read_fused_pf",
        "ferrite_w65_moe_dotrun_gate_up" => "ferrite_w75_moe_dotrun_gate_up_pf",
        "ferrite_w81_moe_dotrun_gu_kw1" => "ferrite_w81_moe_dotrun_gu_kw1_pf",
        "ferrite_w65_moe_dotrun_down" => "ferrite_w75_moe_dotrun_down_pf",
        "ferrite_pk_moe_u4_t8" => "ferrite_pk_moe_u4_t8_pf",
        other => other,
    }
}

/// Wave 75E A: async GDN commit overlap — default OFF, `FERRITE_ASYNC_GDN_COMMIT=1`
/// switches it on for clean A/B. Forces the spec commit/restore onto the ONE
/// existing `aux_stream` side stream (no second side stream is created — the
/// ROCm AQL queue-starvation lesson: one aux stream, reused), and rotates the
/// pinned n_commits staging + device ctrl slot across TWO alternating buffers
/// so consecutive restores never pay the inflight-guard stream synchronize.
/// The next trunk verify still orders strictly after the restore through
/// `restore_done_event` ([`Gfx1201LiveBackend::wait_spec_restore`]).
fn async_gdn_commit_default() -> bool {
    std::env::var("FERRITE_ASYNC_GDN_COMMIT").map(|v| v == "1").unwrap_or(false)
}

/// Wave 75E B: streamlined GDN middle — default OFF, `FERRITE_GDN_FAST_MID=1`
/// switches it on. Skips the pre-step PLE conv-history snapshot when the spec
/// verify block is T=1: every n_commit is then 0 or >= block_len, the restore
/// launches NOTHING, and the snapshot is provably never read (bit-exact;
/// Basalt's in-place T=1 commit skip — a one-row window commits its row in
/// place and the commit passes the layer).
fn gdn_fast_mid_default() -> bool {
    std::env::var("FERRITE_GDN_FAST_MID").map(|v| v == "1").unwrap_or(false)
}

/// Wave 92: overlap DFlash2 drafter `ingest_fc_kv_async` on `aux_stream`
/// between a split trunk graph (`pre` up to Layer-36 tap gather, `post`
/// Layers 36..tail) — opt-in (`FERRITE_SPEC_INGEST_OVERLAP=1`), default `false`.
fn spec_ingest_overlap_default() -> bool {
    std::env::var("FERRITE_SPEC_INGEST_OVERLAP")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Wave 92: direct HSA AQL `OwnedAqlPassTape` dispatch for steady-state
/// `T = 1..=128` exact-trunk steps — default ON in production/bench builds
/// (`FERRITE_AQL_TAPE != "0"` and `FERRITE_NO_HIP_GRAPH` unset; `cfg(test)` defaults
/// `false` so fake-HIP graph unit tests don't touch live `libhsa-runtime64`).
fn aql_tape_default() -> bool {
    if let Ok(v) = std::env::var("FERRITE_AQL_TAPE") {
        return v != "0";
    }
    !cfg!(test) && std::env::var_os("FERRITE_NO_HIP_GRAPH").is_none()
}

/// Wave 92: buffer-disjoint concurrent AQL packet scheduling inside
/// `OwnedAqlPassTape` (`FERRITE_AQL_CONCURRENT != "0"`, default `true`).
fn aql_concurrent_default() -> bool {
    std::env::var("FERRITE_AQL_CONCURRENT")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Default LRU cap for compiled HSA AQL `OwnedAqlPassTape` entries
/// (`FERRITE_MAX_AQL_TAPES` overrides). Each tape pins a device kernarg slab,
/// so bounding the cache prevents unbounded VRAM/GTT growth.
const DEFAULT_MAX_AQL_TAPES: usize = 160;

/// Default LRU cap for exact-trunk HIP Graph executables
/// (`FERRITE_MAX_EXACT_GRAPHS` overrides).
const DEFAULT_MAX_EXACT_GRAPHS: usize = 32;

/// Default LRU cap for split exact-trunk HIP Graph pairs
/// (`FERRITE_MAX_EXACT_SPLIT_GRAPHS` overrides).
const DEFAULT_MAX_EXACT_SPLIT_GRAPHS: usize = 16;

/// Hard upper bound on `exact_graph_seen` entries before pruning keys that are
/// not currently resident in any graph or tape cache.
const MAX_EXACT_GRAPH_SEEN: usize = 2048;

fn env_usize_default(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Wave 92: 180K QSA indexer `ferrite_w92_qsa_select_wide_sampled` (2.40x @ 180K,
/// 0/0 bit-exact) + 40 MiB dynamic `win_max` — default ON (`FERRITE_W92_QSA_IDX != "0"`).
fn w92_qsa_idx_default() -> bool {
    std::env::var("FERRITE_W92_QSA_IDX")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Wave 92: QSA USEL union-table prefill attention (`T >= 64`) — opt-in
/// (`FERRITE_W92_QSA_USEL=1`), default `false`.
fn w92_qsa_usel_default() -> bool {
    std::env::var("FERRITE_W92_QSA_USEL")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Wave 92: low-T persistent MoE (`ferrite_w92_pk_moe_u4_lowt`, 128 threads) —
/// opt-in (`FERRITE_W92_PK_MOE_LOWT=1`), default `false`.
fn w92_pk_moe_lowt_default() -> bool {
    std::env::var("FERRITE_W92_PK_MOE_LOWT")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Wave 92: MoE dotrun prefetch kernels (`ferrite_w92_moe_dotrun_{gate_up,down}`)
/// — opt-in (`FERRITE_W92_MOE_PREFETCH=1`), default `false`.
fn w92_moe_prefetch_default() -> bool {
    std::env::var("FERRITE_W92_MOE_PREFETCH")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// f32 -> BF16 bits (round-to-nearest-even; the `ple_exact::bf16_round`
/// twin) for the PLE seam's H2D write-back.
fn f32_to_bf16_bits(v: f32) -> u16 {
    (ple_exact::bf16_round(v).to_bits() >> 16) as u16
}

/// PLE Layer-2 injection vector capacity: <= 320 words per ADR 0002 (the
/// injection vector crosses H2D overlapped behind Layer 0).
const PLE_INJECT_WORDS: usize = 320;

/// Wave 27A — which Layer-1 PLE engine the exact-trunk seam runs.
///
/// [`PleSeam::Gpu`] is the live default: the CPU [`PleNgramGatherer`]
/// hashes + gathers the `T * 4 KiB` BF16 rows (no projection dequant, no
/// D2H), the rows cross H2D ahead of the Stage-1 dispatch, and the five
/// GPU PLE launches of the tape run inside ONE unbroken stream — zero
/// sync bubble between Layer 0 and Layer 1. The device conv history
/// (`ple_conv_hist_bf16`) replaces `PleState.conv`; only `PleState.ids`
/// (the committed-id window the gatherer hashes against) stays on the
/// host.
///
/// [`PleSeam::Cpu`] keeps the Wave 24B reference seam (D2H hc_stream ->
/// [`PleExact::step`] -> bf16 add -> H2D) for unit tests and parity; the
/// runner strips the tape's five PLE GPU launches on that path.
pub enum PleSeam<'a, 'b> {
    /// The CPU reference engine + its persistent state.
    Cpu(&'a PleExact<'b>, &'b mut PleState),
    /// The CPU-only n-gram gatherer + the committed-id window state.
    Gpu(&'a PleNgramGatherer<'b>, &'b mut PleState),
    /// Wave 29A: lockstep batched decode — the gatherer + ONE committed-id
    /// window per sequence (`states[s]` gathers `token_ids[s]` into row
    /// `s` of the staging buffer).
    GpuBatched(&'a PleNgramGatherer<'b>, &'b mut [PleState]),
    /// Wave 38B: multi-seq speculative verify — the gatherer + ONE
    /// committed-id window per sequence; `states[s]` gathers that
    /// sequence's `block` block rows (`token_ids[s*block ..
    /// (s+1)*block]`) into staging rows `s*block .. s*block+block` and
    /// advances its window by the whole block (the Wave 32A chain
    /// contract, replicated per sequence).
    GpuSpecBatched(&'a PleNgramGatherer<'b>, &'b mut [PleState], usize),
    /// Wave 82: pre-gathered BF16 PLE rows (`[T, PLE_EMBED_DIM]`) computed on
    /// CPU concurrently while the previous async prefill chunk ran on GPU.
    /// Copied straight into pinned `host_ple_e` + async H2D without touching
    /// `PleNgramGatherer` or `PleState`.
    GpuPreGathered(&'a [u16]),
    /// Wave 92: caller wrote BF16 PLE rows directly into [`Gfx1201LiveBackend::host_ple_e_mut_slice`];
    /// skip CPU staging copy and enqueue only `ple_e_bf16` async H2D.
    GpuHostPinned,
}

/// Pinned Qwen4-35B-A3B hidden size (2048). The w4nl WMMA down-projection
/// tiles 64 hidden rows per workgroup (`ferrite_wmma_moe_down.hip`), so its
/// grid x extent is `hidden / 64 = 32`.
const MOE_DOWN_HIDDEN: c_uint = 2048;

/// Pinned QSA QSA-input projection output width: `blk.N.attn_qg.weight`
/// carries `[8192, 2048]` (q 16x256 + output gate 16x256), so the
/// `ferrite_dense_i8_proj_bf16` grid x extent for `QsaQkvProj` is
/// `8192 / 8 = 1024` row blocks (`ferrite_dense_trunk.hip` grid contract).
const QSA_QG_OUT_DIM: c_uint = 8192;

/// Pinned Qwen4-35B-A3B vocab size (248,077) for the LM head kernel arg
/// (`ferrite_lm_head.hip` `vocab` parameter; the stage-1 grid runs one
/// workgroup per 32-word chunk — 7,753 chunks).
const PINNED_VOCAB_SIZE: c_uint = 248_077;
const LM_HEAD_N_CHUNKS: usize = 248_077 / 32 + 1; // 7,753 (div_ceil)
/// Wave 39C: the EXACT INT8 WMMA batched LM head tiles 128 vocab rows per
/// 8-wave block, so its stage-1 grid x extent is
/// `vocab_size.div_ceil(128)` = 1,939 blocks (the scalar 32-row-chunk
/// twins keep [`LM_HEAD_N_CHUNKS`]). The partial-plane STRIDE stays the
/// 32-row chunk count: the kernel writes
/// `partial[(t0 + token) * stride + blockIdx.x * 4 + k]`, so the host
/// readback, the host reduce and the trace oracle are unchanged.
const LM_HEAD_N_CHUNKS_128: usize = (248_077 + 127) / 128; // 1,939 (div_ceil)

/// Stage-1 LM head chunk width: `ferrite_lm_head_i8_argmax` /
/// `ferrite_lm_head_w4_vocab` write one (max logit, argmax id) partial pair per
/// 32 vocab words, so `n_chunks = vocab_size.div_ceil(32)` (7,753 chunks on
/// the pinned 248,077 vocab, ~62 KiB per token over OCuLink).
const LM_HEAD_CHUNK_WORDS: u32 = 32;

// -- Wave 24B: exact-trunk kernel constants (parity-bin twins:
// ferrite_gdn_qsa_parity.rs + ferrite_parity.rs T22-T27). --
/// GDN query L2 scale `1/sqrt(128)` (`ferrite_gdn_recurrent_exact`).
const EXACT_Q_SCALE: f32 = 0.08838834764831845;
/// QSA attention scale `1/sqrt(256)` (`ferrite_attn_qsa_exact_i8`).
const EXACT_ATTN_SCALE: f32 = 0.0625;
/// Non-GGUF container gain: every gain plane reads `1 + w`.
const EXACT_WADD: f32 = 1.0;
/// HC grouped-RMSNorm / qknorm eps (`rms_norm_eps` = 1e-6).
const EXACT_EPS: f32 = 1e-6;
/// HC write-gain inverse branch count (`1 / hc_count` = 0.25).
const EXACT_INV_HC: f32 = 0.25;
/// GDN recurrent l2 eps + softplus cutoff (parity `L2_EPS` / `SP_THR`).
const EXACT_L2_EPS: f32 = 1e-6;
const EXACT_SP_THR: f32 = 20.0;
/// GDN gated-norm act flag: 1 = sigmoid (the container's output_gate_type).
const EXACT_ACT_SIGMOID: u32 = 1;
/// Exact HC read: the FWHT-128 flag on `ferrite_hc_up_mix_quant_i8` (1 for
/// the trunk reads, 0 for the final output collapse).
const EXACT_DO_FWHT: i32 = 1;
const EXACT_NO_FWHT: i32 = 0;
/// Exact MoE intermediate dim (the routed + shared experts' `inter_dim`).
const MOE_INTER_DIM_EXACT: u32 = 512;

/// Wave 24B: the packing context for one exact-tape step — the control
/// block device address, the arena base, the batch width, the model
/// config and the carved GDN V-head count. The per-token conv /
/// gated-norm token index travels separately (the runner derives it
/// from [`exact_token_indices`]).
#[derive(Clone, Copy, Debug)]
pub struct ExactStepCtx<'a> {
    pub control_dev: u64,
    pub arena_base: u64,
    pub batch_t: usize,
    pub cfg: &'a Qwen4ModelConfig,
    pub gdn_n_v_heads: u32,
    /// Wave 29A: independent lockstep sequences in batched decode mode
    /// (1 = the chain/prefill mode; > 1 = `--batch-seqs` batched decode,
    /// where every per-seq phase launches once per sequence with the
    /// per-seq state slot offsets).
    pub n_seqs: usize,
    /// Wave 29A: the sequence index of the CURRENT per-seq launch (0 for
    /// every batched/chain launch; the batched dispatch loop sets 0..n_seqs
    /// for the replicated per-seq phases).
    pub seq: u32,
    /// Wave 29A: the chain-mode prefill STATE slot (the backend's
    /// `seq_slot`): one chain prefill per sequence writes its own GDN
    /// state / conv history / QSA KV pool / PLE conv history slot. Only
    /// read when `n_seqs == 1`.
    pub state_seq: u32,
    /// Wave 32A: speculative state-snapshot planes for the DFlash2 verify
    /// step (`None` on every non-speculative dispatch — the recurrent then
    /// receives a null snapshot pointer and skips the stores).
    pub spec: Option<SpecSnapshots>,
    /// Wave 38B: multi-seq speculative verify block length (`DF_BLOCK`)
    /// when the spec tape dispatches ONE chain-geometry launch per
    /// sequence (rows `[s*block .. s*block + block]`, state slot `s`);
    /// `0` on every other dispatch (chain spec and plain batched decode
    /// keep their Wave 32A / Wave 30B packs byte-identical).
    pub spec_block: u32,
    /// Wave 75D: persistent single-launch MoE tail active (`ferrite_pk_moe_u4_t8`
    /// wrote `moe_combined_f32` at `top_k = 1`).
    pub pk_moe: bool,
}

/// Wave 32A: device addresses of the speculative rollback planes, carved
/// once by [`Gfx1201LiveBackend::enable_dflash2_spec`] (setup time; zero
/// steady-state allocations). Both chain (`c == 1`) and multi-seq modes.
///
/// Wave 42C layouts — the snap7 GDN spec (the Wave 40A anchor-replay
/// planes `gdn_conv_replay` / `gdn_ab_replay` are GONE: the verify's
/// conv/ab rows ride the shared `gdn_conv_out` / `gdn_ab_f32` scratch
/// planes, and the commit is a zero-replay gather of the state snaps).
/// * `gdn_state_snaps`: `[c][DF_BLOCK - 1][n_gdn][n_v * 128 * 128]`
///   f32 — the spec recurrent's post-token state snapshots (7 slots at
///   DF_BLOCK = 8; 420 MiB at c = 1, 1.68 GiB at c = 4). The gather
///   commit copies slot `n_commit - 1` into `gdn_state_all`; a
///   sequence that committed the full block needs ZERO work (the
///   direct final-state write already IS S_8).
/// * `gdn_conv_snaps`: `[c][DF_BLOCK - 1][n_gdn][3][conv_ch]` bf16 — the
///   post-token-t GDN conv histories written by
///   `ferrite_gdn_conv1d_silu_exact_spec`; slot `n_commit - 1` restores every
///   layer in ONE gather (the live `qkv_bf16` plane is layer-reused, so a
///   gather from it would be wrong for early layers).
/// * `ple_conv_pre`: `[c][9][8192]` bf16 — the pre-step PLE conv history
///   (the restore kernel gathers from this + this step's `ple_gvn_bf16`
///   rows; the gvn plane is written once per step and stays intact).
#[derive(Clone, Copy, Debug)]
pub struct SpecSnapshots {
    pub gdn_state_snaps: u64,
    pub gdn_conv_snaps: u64,
    pub ple_conv_pre: u64,
    /// Sequence count the planes were carved for (1 = chain form, the
    /// per-seq region strides below are 0; > 1 = `[seq]` regions).
    pub c_seqs: u64,
    /// Wave 38B: per-sequence snapshot region strides (BYTES) for the
    /// multi-seq spec verify (`n_seqs > 1`). The multi-seq decode step
    /// lays the planes out as `[seq][t][layer][...]` — C contiguous
    /// copies of the chain layout — so a per-seq rollback is the SAME
    /// one-contiguous-copy restore as c=1. `0` selects the chain
    /// `[t][layer][ns][...]` form (c=1 prefill/decode; zero churn).
    pub conv_region: u64,
    pub ple_region: u64,
}

/// Wave 58A D1: the spec-restore HIP Graph state. The ctrl slot holds
/// `n_commits[0..C]` as u32 on the device (one pinned H2D OUTSIDE the
/// graph); the three ctrl-slot restore twins read it, so ONE fixed graph
/// structure serves every n_commit[0..C] combination (capture on call 2,
/// zero recaptures after — the Wave 33A deferred-capture contract).
pub struct SpecRestoreState {
    /// Device ctrl slot (64 B; the first 16 B carry n_commits[0..4]).
    /// Wave 75E A: with `FERRITE_ASYNC_GDN_COMMIT=1` this is slot A of an
    /// alternating two-slot rotation (`ctrl_b` is slot B); with the flag
    /// off it is the single ctrl slot exactly as before.
    pub ctrl: u64,
    /// Wave 75E A: second device ctrl slot (0 when the flag is off).
    pub ctrl_b: u64,
    /// Pinned host staging for the n_commits H2D.
    pub staging: PinnedHost,
    /// Wave 75E A: second pinned staging (`None` when the flag is off) so
    /// consecutive restores never overwrite an in-flight H2D source and
    /// never pay the inflight-guard stream synchronize.
    pub staging_b: Option<PinnedHost>,
    /// Wave 75E A: which staging/ctrl pair the NEXT graph-path restore
    /// uses (flipped after each graph-path H2D while the flag is on).
    pub toggle: bool,
    /// Captured restore graphs keyed by `(c_seqs, block_len, ctrl_slot)`.
    pub graphs: HashMap<(u64, u64, u64), HipGraphExecGuard>,
    /// Per-key call counter gating the deferred capture (capture on the
    /// SECOND call; the first call runs the eager burst).
    pub seen: HashMap<(u64, u64, u64), u32>,
    /// True while the pinned staging's H2D may still be in flight (the
    /// next restore stream-syncs before a pinned overwrite).
    pub inflight: bool,
    /// Successful restore-graph captures.
    pub captures: u64,
    /// Successful restore-graph `hipGraphLaunch` replays.
    pub replays: u64,
}

/// Steady-state dispatch mode for [`Gfx1201LiveBackend`] (Wave 8 Slice B).
///
/// [`AqlDispatchMode::HipStream`] launches every planned step through the
/// HIP stream (the Wave 4 path). [`AqlDispatchMode::AqlRing`] replays the
/// recorded [`AqlTape`] into an attached [`AqlRingWriter`] instead: one
/// zero-alloc HSA packet publish per recorded dispatch, no per-step
/// re-pack. The mode is a live-loop policy knob; the backend records the
/// tape in both modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AqlDispatchMode {
    /// Per-step HIP stream launches (default; the Wave 4 contract).
    #[default]
    HipStream,
    /// Steady-state AQL ring replay of the recorded tape.
    AqlRing,
}

/// Error surface of the AQL tape replay hook (Wave 8 Slice B) and the
/// Wave 9 Slice C closed-loop embedding injection / stage-2 argmax path.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// No tape is recorded for this batch width yet (step 1 must run the
    /// HIP launch path first).
    #[error("no AQL tape recorded for batch_t {batch_t}")]
    TapeNotRecorded { batch_t: usize },
    /// HSA ring publish/doorbell failure.
    #[error("hal: {0}")]
    Hal(#[from] ferrite_hal::HalError),
    /// The stage-2 reducer got slice lengths that disagree with each other
    /// or with `vocab_size.div_ceil(32)` chunks.
    #[error("lm head partial length mismatch: {logits} logits vs {ids} ids (expected {expected} chunks)")]
    PartialLengthMismatch { logits: usize, ids: usize, expected: usize },
    /// Every stage-1 partial was filtered (NaN logit or out-of-range id):
    /// no valid argmax candidate remains.
    #[error("lm head partials contain no valid argmax candidate")]
    NoValidCandidate,
    /// Embedding injection / partial readback need the activation scratch
    /// planes: build the backend with [`Gfx1201LiveBackend::new_with_bindings`].
    #[error("embedding injection and argmax readback need the activation scratch planes (build with new_with_bindings)")]
    NoScratch,
    /// More active tokens than the pre-allocated host buffers hold.
    #[error("batch of {batch} tokens exceeds the pre-allocated capacity of {max_batch}")]
    BatchTooLarge { batch: usize, max_batch: usize },
    /// An embedding row is not exactly `hidden_size` BF16 words.
    #[error("token {index} embedding has {got} BF16 words, expected {expected}")]
    EmbedWidthMismatch { index: usize, got: usize, expected: usize },
    /// The inner [`ExecutionBackend::execute_step`] leg failed.
    #[error("decode step failed: {0}")]
    Backend(String),
}

/// Sampled-token readback capacity: one `u32` per scheduled row; the
/// scheduler caps concurrent sequences at `MAX_NUM_SEQS_CAP` (8) and the
/// DFlash2 bonus keeps one token per row per step, so 64 rows is generous.
const SAMPLED_TOKEN_CAPACITY: usize = 64;

/// Wave 97 / v0.2: maximum token rows handled by the on-GPU LM-head top-64
/// reducer (`C = 4` sequences x `block_len = 8` = 32 rows).
const LM_TOPK_MAX_ROWS: usize = 32;

/// Wave 97 / v0.2: normalize the `seq_slot` component of [`ExactGraphKey`].
/// In `paged_qsa_mode` with `spec_anchor_mode == true`, every stateful kernel
/// reads its physical slot dynamically from `StepControlSlot::flags`, so ONE
/// AQL `PassTape` / HIP graph serves all active slot subsets (`0u32`).
/// For non-spec `C = 1` prefill in `paged_qsa_mode`, keep `active_slot0` so
/// direct GDN/PLE prefill pointers address that physical slot.
#[inline]
const fn exact_graph_key_seq_slot(
    paged_qsa_mode: bool,
    spec_anchor_mode: bool,
    active_slot0: u32,
    seq_slot: u32,
) -> u32 {
    if paged_qsa_mode {
        if spec_anchor_mode {
            0
        } else {
            active_slot0
        }
    } else {
        seq_slot
    }
}

/// Wave 97 / v0.2: sort, deduplicate, and coalesce logical indices into
/// contiguous `(start, len)` runs for minimal H2D page-table updates.
fn coalesce_contiguous_indices(indices: &mut [usize]) -> Vec<(usize, usize)> {
    if indices.is_empty() {
        return Vec::new();
    }
    indices.sort_unstable();
    let mut runs = Vec::new();
    let mut start = indices[0];
    let mut len = 1usize;
    let mut prev = indices[0];
    for &idx in &indices[1..] {
        if idx == prev {
            continue;
        }
        if idx == prev + 1 {
            len += 1;
        } else {
            runs.push((start, len));
            start = idx;
            len = 1;
        }
        prev = idx;
    }
    runs.push((start, len));
    runs
}

/// Wave 97 / v0.2: coalesce consecutive ascending physical page IDs while
/// preserving their logical backup order: each entry is
/// `(start_phys_page, run_len, backup_page_offset)`.
fn coalesce_physical_page_runs(phys_pages: &[u32]) -> Vec<(u32, usize, usize)> {
    if phys_pages.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut run_start_phys = phys_pages[0];
    let mut run_len = 1usize;
    let mut backup_off = 0usize;
    for (i, &pg) in phys_pages.iter().enumerate().skip(1) {
        if pg == run_start_phys.wrapping_add(run_len as u32) {
            run_len += 1;
        } else {
            runs.push((run_start_phys, run_len, backup_off));
            run_start_phys = pg;
            run_len = 1;
            backup_off = i;
        }
    }
    runs.push((run_start_phys, run_len, backup_off));
    runs
}

/// Wave 78B: a host-RAM snapshot of the three persistent recurrent planes
/// (`gdn_state_all` + `gdn_conv_state_all` + `ple_conv_hist_bf16`) captured
/// by [`Gfx1201LiveBackend::save_recurrent_checkpoint`] at a prompt-prefix
/// boundary. Restoring it (plus the QSA KV pages that stayed resident for
/// the same prefix) lets a multi-turn request skip re-prefilling the shared
/// prefix. ~60 MiB at the live geometry.
#[derive(Clone, Debug)]
pub struct RecurrentCheckpoint {
    /// `gdn_state_all` plane bytes (f32 `[n_gdn, n_seqs, n_v, 128, 128]`).
    pub gdn_state: Vec<u8>,
    /// `gdn_conv_state_all` plane bytes (bf16 conv rollback history).
    pub gdn_conv_state: Vec<u8>,
    /// `ple_conv_hist_bf16` plane bytes (bf16 PLE dilated conv history).
    pub ple_conv_hist: Vec<u8>,
    /// Wave 80: `qsa_idx_tail_k_all` 16-slot raw-K ring (`40 KiB` across 10 QSA layers).
    pub qsa_idx_tail_k: Vec<u8>,
}

/// Wave 80: host-RAM backup of the leading `n_pages` of QSA KV + block-key
/// pages across all 10 QSA layers, used to shield a long resident session
/// (35K–640K) from being evicted by a short auxiliary request (e.g. 267-token
/// background classifier/title call).
#[derive(Clone, Debug)]
pub struct QsaKvPrefixBackup {
    pub n_pages: usize,
    pub k_pages: Vec<Vec<u8>>,
    pub v_pages: Vec<Vec<u8>>,
    pub k_scales: Vec<Vec<u8>>,
    pub v_scales: Vec<Vec<u8>>,
    pub blk_k: Vec<Vec<u8>>,
}

impl QsaKvPrefixBackup {
    /// Total host-RAM bytes held across all QSA KV page, scale, and block-key buffers.
    pub fn byte_len(&self) -> usize {
        self.k_pages
            .iter()
            .chain(self.v_pages.iter())
            .chain(self.k_scales.iter())
            .chain(self.v_scales.iter())
            .chain(self.blk_k.iter())
            .map(|v| v.len())
            .sum()
    }
}

/// Wave 9 Slice C — stage-2 on-host argmax reduction over the LM head
/// stage-1 partials written by `ferrite_lm_head_i8_argmax` /
/// `ferrite_lm_head_w4_vocab`.
///
/// The stage-1 kernels emit one (max logit, argmax id) pair per
/// `LM_HEAD_CHUNK_WORDS` (32) vocab words, so a token carries
/// `n_chunks = vocab_size.div_ceil(32)` partials (7,753 for the pinned
/// 248,077 vocab — only ~62 KiB over OCuLink instead of a 969 KiB full
/// logits row). The reduction:
/// - skips NaN logits and negative / out-of-range ids
///   (`id < 0 || id >= vocab_size as i32`);
/// - keeps the FIRST chunk that attains the maximum (strict `>` in
///   ascending chunk order), so exact ties resolve to the lowest vocab id
///   — the GPU kernel contract;
/// - errors when the slice lengths disagree with each other or with
///   `n_chunks`, or when no valid candidate survives filtering.
pub fn reduce_lm_head_partials(
    partial_logits: &[f32],
    partial_ids: &[i32],
    vocab_size: u32,
) -> Result<(u32, f32), RuntimeError> {
    let n_chunks = vocab_size.div_ceil(LM_HEAD_CHUNK_WORDS) as usize;
    if partial_logits.len() != n_chunks || partial_ids.len() != n_chunks {
        return Err(RuntimeError::PartialLengthMismatch {
            logits: partial_logits.len(),
            ids: partial_ids.len(),
            expected: n_chunks,
        });
    }
    let mut best: Option<(u32, f32)> = None;
    for (&logit, &id) in partial_logits.iter().zip(partial_ids.iter()) {
        if logit.is_nan() || id < 0 || id >= vocab_size as i32 {
            continue;
        }
        let id = id as u32;
        let replaces = match best {
            Some((_, best_logit)) => logit > best_logit,
            None => true,
        };
        if replaces {
            best = Some((id, logit));
        }
    }
    best.ok_or(RuntimeError::NoValidCandidate)
}

/// Wave 14 Slice C: the live decode-graph selection policy by batch width.
///
/// `batch_tokens >= 4` routes the MoE layers through the M=16
/// grouped-expert WMMA pair ([`DecodeGraphOptions::r9700_batched_m16`]:
/// each expert is decoded once per <= 16-token group); below the band
/// (`T = 1..3`) the per-slot Wave 6/7 pair stays
/// ([`DecodeGraphOptions::r9700_fast`]) — a 3-token batch fills at most
/// 1.5 of 16 group rows, so grouping cannot pay there. The FP8 trunk band
/// (`T >= 16`) and the w4 LM head are unchanged in both branches.
pub fn select_decode_options(batch_tokens: usize) -> DecodeGraphOptions {
    if batch_tokens >= 4 {
        DecodeGraphOptions::r9700_batched_m16(batch_tokens as u32)
    } else {
        DecodeGraphOptions::r9700_fast(batch_tokens as u32)
    }
}

fn qsa_staging_layout(max_batch: usize) -> (usize, usize, usize, usize, usize) {
    let align64 = |n: usize| (n + 63) & !63;
    let vec_bytes = align64(max_batch.max(1) * std::mem::size_of::<u32>());
    let pos_off = 0;
    let s2p_off = vec_bytes;
    let nsel_off = vec_bytes * 2;
    let sel_off = vec_bytes * 3;
    let sel_bytes = align64(max_batch.max(1) * EXACT_QSA_SELECTED_STRIDE * std::mem::size_of::<i32>());
    let total = (sel_off + sel_bytes).max(64);
    (pos_off, s2p_off, nsel_off, sel_off, total)
}

struct PreallocHostBuffers {
    partial_logits: PinnedHost,
    partial_ids: PinnedHost,
    argmax_logits: PinnedHost,
    argmax_ids: PinnedHost,
    topk_logits: PinnedHost,
    topk_ids: PinnedHost,
    embed_staging: PinnedHost,
    ple_e: PinnedHost,
    qsa_staging: PinnedHost,
    control_pin: PinnedHost,
    n_chunks: usize,
}

/// Pre-allocate the Wave 9 Slice C host buffers once at startup (never in
/// steady state): the `max_batch * n_chunks` stage-2 partial readback
/// buffers and the `max_batch * hc_count * hidden_size` BF16 embedding H2D
/// staging, plus the pinned QSA/PLE/control/argmax staging buffers.
fn prealloc_host_buffers(
    rt: &Arc<HipRuntime>,
    cfg: &Qwen4ModelConfig,
    max_batch: usize,
) -> PreallocHostBuffers {
    let n_chunks = cfg.vocab_size.div_ceil(LM_HEAD_CHUNK_WORDS as usize);
    let partial_bytes = (max_batch * n_chunks * std::mem::size_of::<f32>()).max(64);
    let argmax_bytes = (max_batch * std::mem::size_of::<f32>()).max(64);
    let topk_bytes = LM_TOPK_MAX_ROWS * 64 * std::mem::size_of::<f32>();
    let ple_bytes = (max_batch * ple_exact::PLE_EMBED_DIM * std::mem::size_of::<u16>()).max(64);
    let (_, _, _, _, qsa_bytes) = qsa_staging_layout(max_batch);
    PreallocHostBuffers {
        partial_logits: PinnedHost::alloc(rt, partial_bytes)
            .expect("pinned partial logits staging must allocate"),
        partial_ids: PinnedHost::alloc(rt, partial_bytes)
            .expect("pinned partial ids staging must allocate"),
        argmax_logits: PinnedHost::alloc(rt, argmax_bytes)
            .expect("pinned argmax logits staging must allocate"),
        argmax_ids: PinnedHost::alloc(rt, argmax_bytes)
            .expect("pinned argmax ids staging must allocate"),
        topk_logits: PinnedHost::alloc(rt, topk_bytes)
            .expect("pinned topk logits staging must allocate"),
        topk_ids: PinnedHost::alloc(rt, topk_bytes)
            .expect("pinned topk ids staging must allocate"),
        // Wave 58A D1: pinned (hipHostAlloc) embed staging — the async
        // H2D enqueues without the runtime's pageable bounce staging.
        embed_staging: PinnedHost::alloc(rt, max_batch * cfg.hc_count * cfg.hidden_size * 2)
            .expect("pinned embed staging must allocate"),
        ple_e: PinnedHost::alloc(rt, ple_bytes)
            .expect("pinned ple staging must allocate"),
        qsa_staging: PinnedHost::alloc(rt, qsa_bytes)
            .expect("pinned qsa staging must allocate"),
        control_pin: PinnedHost::alloc(rt, 64)
            .expect("pinned control staging must allocate"),
        n_chunks,
    }
}

/// Slice-A dispatch geometry: the compiled plan carries no grid/block, so
/// the grid scales with the batch token count `T` and the block comes from
/// each kernel's `__launch_bounds__` ([`kernel_block_threads`]). The Wave 6/7
/// WMMA kernels carry exact per-kernel grids ([`kernel_grid_dims`]); the
/// Wave 16 dense trunk projections carry exact per-phase grids
/// ([`phase_grid_dims`]). Dynamic LDS is 0 for every manifest kernel (static
/// LDS is automatic; the zero-spill gate pins `.private_segment_fixed_size`
/// to 0 B).
pub(crate) fn dispatch_geometry(
    step: &KernelStep,
    t_tokens: usize,
    gdn_n_v_heads: u32,
) -> ([c_uint; 3], [c_uint; 3], usize) {
    let kernel = manifest_kernel_name(step.kernel);
    let grid = phase_grid_dims(step, kernel, t_tokens, gdn_n_v_heads);
    let block = [kernel_block_threads(kernel), 1, 1];
    (grid, block, 0)
}

/// Wave 20: the GDN V-head count the `gdn_state_ping` / `gdn_state_pong`
/// planes were actually carved for (`carve` floors the plane at
/// [`crate::layer_bindings::GDN_STATE_MIN_HEADS`]). The recurrent
/// kernel's `grid_y` and `n_v_heads` argument MUST equal this value —
/// never a hardcoded constant — so the state write can never cross the
/// slice boundary (the live fault: 32-head writes into a 16-head carve).
pub(crate) fn gdn_state_heads(scratch: &ActivationScratchLayout) -> u32 {
    (scratch.gdn_state_pong.byte_len / (128 * 128 * 4)) as u32
}

/// Exact grid dimensions for one manifest kernel name (Wave 8 Slice B).
///
/// The Wave 6/7 WMMA kernels own their geometry (cited from the kernel
/// sources); every other kernel keeps the batch-scaled 1-D grid
/// `[max(T, 1), 1, 1]`:
/// - `ferrite_wmma_moe_trellis_u4_i8` (`ferrite_wmma_fp8_gemm.hip`): Wave 11 64-CU
///   grid — one workgroup per 64-column group x slot —
///   `[inter_dim / 64, n_slots, 1]` = `[8, T * 8, 1]`, block 128.
/// - `ferrite_wmma_moe_w4nl_down_i8` (`ferrite_wmma_moe_down.hip`): one workgroup
///   per 64 hidden rows x slot — `[hidden / 64, n_slots, 1]`, block 128.
///   `hidden = 2048` (pinned Qwen4-35B-A3B) -> `[32, T * 8, 1]`. Wave 14
///   Slice C: the y extent carries the top-k slot factor like the trellis
///   twin (the old `[32, T, 1]` left 7/8 of the routed slots un-projected).
/// - `ferrite_wmma_moe_trellis_grouped_m16` /
///   `ferrite_wmma_moe_w4nl_down_grouped_m16` (`ferrite_wmma_moe_grouped.hip`):
///   one workgroup per 64-column tile x active group —
///   `[inter_dim / 64, n_groups, 1]` / `[hidden / 64, n_groups, 1]`,
///   block 128, `n_groups = ceil(T * top_k / 16)` (the full-tile group
///   count of the GPU-parity bench grid; the live bucketer packs exactly
///   this many M=16 tiles when every tile is full).
/// - `ferrite_gdn_conv1d_silu` (`ferrite_gdn_conv_scan.hip`): one Wave32 block per
///   32 conv channels x commit row — `[ceil(n_channels / 32), T, 1]`,
///   block 32.
/// - `ferrite_qknorm_rope_kv_store_i8` / `ferrite_qknorm_rope_kv_store_i4r`
///   (`ferrite_qknorm_rope_kv.hip`): one 256-thread block per token x head
///   task — `[T, n_q_heads + n_kv_heads, 1]` = `[T, 18, 1]`, block 256.
/// - `ferrite_wmma_fp8_gemm_64cu` (`ferrite_wmma_fp8_gemm.hip`): persistent
///   64-CU grid-stride — `[512, 1, 1]`, block 128.
/// - `ferrite_hc_write_residual` (`ferrite_hc_norm_quant.hip`): one Wave32 block
///   per 128-element hidden block x token — `[hidden / 128, T, 1]` =
///   `[16, T, 1]`, block 32.
/// - `ferrite_dense_i8_proj_bf16` / `ferrite_dense_bf16_proj` /
///   `ferrite_shexp_i8_gate_up_silu_had` (`ferrite_dense_trunk.hip`): the grid
///   depends on the projection width, which is a property of the plan
///   phase, not the kernel name — see [`phase_grid_dims`]. The name-keyed
///   fallback here keeps the Wave 14 `[ceil(out / 8), T, 1]` default.
fn kernel_grid_dims(kernel: &str, t_tokens: usize) -> [c_uint; 3] {
    let slots = (t_tokens.max(1)) as c_uint;
    match kernel {
        // Wave 11: 64-CU geometry — one workgroup per 64-column group x
        // slot: [inter_dim / 64, 8 slots per token, 1] = [8, T*8, 1]
        // = 64 workgroups at T = 1 (100% of the R9700's 64 CUs).
        "ferrite_wmma_moe_trellis_u4_i8" => [512 / 64, slots * 8, 1],
        "ferrite_wmma_moe_w4nl_down_i8" => [MOE_DOWN_HIDDEN / 64, slots * 8, 1],
        // Wave 12/14: M=16 grouped-expert pair — one workgroup per
        // 64-column tile x group (ferrite_wmma_moe_grouped.hip header).
        "ferrite_wmma_moe_trellis_grouped_m16" => [512 / 64, grouped_m16_groups(t_tokens), 1],
        "ferrite_wmma_moe_w4nl_down_grouped_m16" => {
            [MOE_DOWN_HIDDEN / 64, grouped_m16_groups(t_tokens), 1]
        }
        // Wave 14: GDN short conv (grid ceil(n_channels / 32) x T) and the
        // fused QK-norm/RoPE/KV store (grid T x (n_q + n_kv) head tasks).
        "ferrite_gdn_conv1d_silu" => [(GDN_CONV_CHANNELS / 32) as c_uint, slots, 1],
        "ferrite_qknorm_rope_kv_store_i8" | "ferrite_qknorm_rope_kv_store_i4r" => {
            [slots, QSA_NORM_TASKS as c_uint, 1]
        }
        // Wave 18: GDN recurrent — one Wave32 per (v_row 0..127, v_head
        // 0..31) (ferrite_gdn_recurrent.hip grid (128, n_v_heads)), block 32.
        "ferrite_gdn_recurrent_k128_v128" => [128, 32, 1],
        // Wave 18: QSA decode — one 128-thread block per query head x
        // token (ferrite_attn_qsa_decode.hip grid (16, T)), block 128.
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8" => [16, slots, 1],
        // Wave 18: DFlash2 tap gather — flat copy of T * hidden bf16
        // elements, 256 threads per block (ferrite_dflash2.hip), block 256.
        "ferrite_dflash2_tap_gather" => {
            [(slots * MOE_DOWN_HIDDEN).div_ceil(256), 1, 1]
        }
        // Wave 18: single-Wave32 verify + step advance (grid (1, 1, 1)).
        "ferrite_dflash2_couple_verify" | "ferrite_step_advance_v1" => [1, 1, 1],
        // Wave 16: 4-branch HC write-back — one Wave32 per 128-element
        // hidden block x token (ferrite_hc_norm_quant.hip grid (16, T)).
        "ferrite_hc_write_residual" | "ferrite_hc_write_residual_f32" => [MOE_DOWN_HIDDEN / 128, slots, 1],
        // Wave 16: LM head stage-1 — one 256-thread block per 32-word
        // vocab chunk x token (ferrite_lm_head.hip: chunk = blockIdx.x,
        // tok = blockIdx.y) — [n_chunks, T, 1].
        "ferrite_lm_head_i8_argmax" | "ferrite_lm_head_w4_vocab" => {
            [LM_HEAD_N_CHUNKS as c_uint, slots, 1]
        }
        "ferrite_wmma_fp8_gemm_64cu" => [512, 1, 1],
        _ => [slots, 1, 1],
    }
}

/// Wave 16 Slice A: phase-exact grid for the dense trunk projections.
/// `ferrite_dense_i8_proj_bf16` / `ferrite_dense_bf16_proj` grid `(ceil(out_dim /
/// 8), T, 1)` and `ferrite_shexp_i8_gate_up_silu_had` grid `(inter_dim / 128,
/// T, 1)` (`ferrite_dense_trunk.hip` header): the extent follows the bound
/// projection's output width, which the plan phase pins (the kernel name is
/// shared). Every other phase keeps the name-keyed [`kernel_grid_dims`].
fn phase_grid_dims(
    step: &KernelStep,
    kernel: &str,
    t_tokens: usize,
    gdn_n_v_heads: u32,
) -> [c_uint; 3] {
    let slots = (t_tokens.max(1)) as c_uint;
    match step.phase {
        // ssm_inz [6144, 2048] -> ceil(6144 / 8) = 768 row blocks.
        PlanPhase::GdnInProj => [GDN_CONV_CHANNELS as c_uint / 8, slots, 1],
        // Ferrite v0.3 Tier 2: one 256-thread workgroup per token — the
        // kernel tiles the rank dimension through its 256-float LDS and
        // strides the output rows internally (ferrite_lora_side_branch.hip).
        PlanPhase::LoraSideBranch => [slots, 1, 1],
        // Wave 20: one Wave32 per (v_row 0..127, v_head 0..n_v) — grid_y
        // equals the V-head count the state planes were carved for, never
        // a hardcoded constant (the 16-carve / 32-launch mismatch
        // overflowed gdn_state_pong into the grp_* descriptors).
        PlanPhase::GdnRecurrent => [128, gdn_n_v_heads, 1],
        // ssm_out [2048, 4096] and attn_output [2048, 4096]: 2048 rows.
        PlanPhase::GdnOutProj | PlanPhase::QsaOutProj => [MOE_DOWN_HIDDEN / 8, slots, 1],
        // attn_qg [8192, 2048] (q 4096 + gate 4096): 1024 row blocks.
        PlanPhase::QsaQkvProj => [QSA_QG_OUT_DIM / 8, slots, 1],
        // Shared expert: inter_dim 512 -> 4 blocks of 128 outputs.
        PlanPhase::SharedExpGateUp => [512 / 128, slots, 1],
        // ffn_down_shexp [2048, 512]: 2048 output rows.
        PlanPhase::SharedExpDown => [MOE_DOWN_HIDDEN / 8, slots, 1],
        _ => kernel_grid_dims(kernel, t_tokens),
    }
}

/// Full-tile M=16 grouped-MoE group count for `T` tokens:
/// `ceil(T * MOE_TOP_K / MOE_TILE_M)` (the `ferrite-gpu-bench` parity grid).
fn grouped_m16_groups(t_tokens: usize) -> c_uint {
    ((t_tokens.max(1) * crate::scheduler::MOE_TOP_K) as c_uint).div_ceil(crate::scheduler::MOE_TILE_M as c_uint)
}

/// Threads per workgroup for one manifest kernel name, taken from the
/// kernel's `__launch_bounds__` in `kernels/hip/gfx1201/*.hip`. Every
/// remaining manifest kernel (the Wave32 pair set) is `__launch_bounds__(32)`.
fn kernel_block_threads(kernel: &str) -> c_uint {
    match kernel {
        // Ferrite v0.3 Tier 2: the LoRA side branch runs 8 waves (256
        // threads) — the rank tiling and the output-row stride are
        // blockDim-dynamic (ferrite_lora_side_branch.hip).
        "ferrite_lora_side_branch_v1" => 256,
        // Wave 11: the fused router runs 16 waves per token (512 threads;
        // dynamically compatible with 256-thread callers via blockDim.x).
        "ferrite_hc_read_rmsnorm_had_i8" => 512,
        // Wave 44A: the router re-bodies at 1024 threads (32 waves x 8
        // experts; the w44a_probe leg R measured 0.67-0.69x at every
        // T = 1/8/16/32, bit-exact). The body stays blockDim-dynamic, so
        // the 256-thread parity callers keep working. Wave 48A: the fused
        // router+builder twin shares the 1024-thread mapping.
        "ferrite_router_topk8_fused"
        | "ferrite_router_topk8_fused_buildgrp"
        | "ferrite_w84_qsa_select_top512_1024"
        | "ferrite_w92_qsa_select_chunk_top512"
        | "ferrite_w92_qsa_select_wide_sampled" => 1024,
        "ferrite_dflash2_tap_gather"
        | "ferrite_qsa_usel_prefill_gqa8_i8"
        | "ferrite_qknorm_rope_kv_store_i8"
        | "ferrite_qknorm_rope_kv_store_i4r"
        | "ferrite_lm_head_i8_argmax"
        // Wave 43A: the batched shexp gate_up twin re-bodies as the EXACT
        // INT8 WMMA kernel (T_TILE = 16, 8 waves x 16 rows per workgroup).
        | "ferrite_shexp_i8_gate_up_silu_had_batched"
        // Wave 52A D3: the fused gate+gate_up twin (256 threads).
        | "ferrite_shexp_i8_gate_up_silu_had_fused"
        // Wave 43A: the batched up-mix companion re-bodies as the
        // T_TILE = 4 / 256-thread high-parallelism form; the batched
        // down+inject companion keeps the single twin's 256-thread block.
        | "ferrite_hc_up_mix_quant_i8_batched"
        | "ferrite_hc_down_inj_fp8_batched"
        // Wave 51A: the batched BF16 WMMA HC gate twins (T >= 8).
        | "ferrite_hc_up_mix_quant_i8_wmma"
        | "ferrite_hc_down_inj_fp8_wmma"
        | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
        | "ferrite_w81_hc_down_inj_fp8_wmma_t32"
        | "ferrite_lm_head_w4_vocab"
        | "ferrite_dense_i8_proj_bf16"
        | "ferrite_shexp_i8_gate_up_silu_had"
        | "ferrite_dense_bf16_proj"
        // Wave 30A: the batched dense companions (256 threads, except the
        // shexp gate_up twin which runs 16 waves = 512). Wave 39C: the
        // scalar bf16 twin (T_TILE = 8) keeps the 256-thread block.
        | "ferrite_dense_i8_proj_bf16_batched"
        | "ferrite_dense_i8_proj_f32_batched"
        | "ferrite_w81_dense_i8_proj_bf16_t64"
        | "ferrite_w81_dense_i8_proj_f32_t64"
        | "ferrite_dense_i8_proj_bf16_batched_scalar"
        | "ferrite_lm_head_i8_argmax_batched_scalar"
        | "ferrite_dense_trellis_u5_proj_bf16_batched"
        // Wave 34A: the TT = 16 trellis twin (256 threads).
        | "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
        // Wave 37A: the unified WMMA trellis kernel (eight waves).
        | "ferrite_dense_trellis_u5_proj_bf16_wmma"
        // Wave 55A: the dual-M-tile (T_TILE = 32) twins (eight waves).
        | "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
        // Wave 66A / 67A: unit-tiled SWAR TrellisU5 WMMA twins (eight waves).
        | "ferrite_w66_trellis_u5_wmma"
        | "ferrite_w66_trellis_u5_wmma_t32"
        | "ferrite_w81_trellis_u5_wmma_t64"
        | "ferrite_w81_moe_build_groups_m16_fast"
        | "ferrite_w82_moe_build_groups_m64_fast"
        | "ferrite_w83_moe_build_groups_m128_fast"
        | "ferrite_w83_router_topk8_wmma_t16"
        | "ferrite_w83_trellis_u5_decode_i8"
        | "ferrite_w83_dense_i8_proj_bf16_t128"
        | "ferrite_w83_dense_i8_proj_f32_t128"
        | "ferrite_w83_dense_i8_rowscale_bf16_t128"
        | "ferrite_w88_dense_i8_proj_bf16_t128"
        | "ferrite_w88_dense_i8_proj_f32_t128"
        | "ferrite_w88_dense_i8_rowscale_bf16_t128"
        | "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
        | "ferrite_w83_hc_down_inj_fp8_wmma_t64"
        | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
        | "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"
        | "ferrite_w83_qsa_select_top512_local"
        | "ferrite_w83_qsa_select_top512_merge"
        | "ferrite_w81_gdn_wy_scan_c64"
        | "ferrite_w88_gdn_wy_scan_c64_v4"
        | "ferrite_lm_head_i8_argmax_batched_t32"
        | "ferrite_lm_head_i8_argmax_batched"
        // Wave 75B: the screened bit-plane LM head pair (T_TILE = 8,
        // trailing t_total; the exact pass is the screen's second launch).
        | "ferrite_lm_head_i8p_screen"
        | "ferrite_lm_head_i8p_exact"
        | "ferrite_w87_lm_head_reduce_argmax"
        | "ferrite_w88_lm_head_reduce_topk64"
        | "ferrite_w87_hc_grouped_rmsnorm_scale_only"
        | "ferrite_w87_hc_down_inj_pf2_bal_nonorm"
        | "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"
        | "ferrite_w87_hc_write_bf16_slots_scale_1cta"
        | "ferrite_w87_hc_write_attn_scale_1cta"
        | "ferrite_w88_hc_pf2_prep_fp8_norm"
        | "ferrite_w88_hc_down_inj_pf2_bal_folded"
        | "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
        | "ferrite_w90_router_scores_e32_bf16"
        | "ferrite_w90_router_topk8_buildgrp_from_logits"
        | "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
        | "ferrite_w90_gdn_spec_restore_state_fp16snap"
        | "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
        | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
        | "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
        | "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16"
        | "ferrite_w91_shexp_gate_up_silu_wmma_t16"
        | "ferrite_w91_dense_bf16_proj_wmma_t16"
        | "ferrite_w91_router_topk8_wmma_fused_buildgrp"
        | "ferrite_w92_qsa_select_merge_top512"
        | "ferrite_w92_usel_build_g16"
        | "ferrite_w92_attn_usel_gqa8_i8"
        // Wave 97 / v0.2: shared dynamic paged QSA + batched spec PLE (256 threads).
        | "ferrite_w97_spec_restore_ple_slots"
        | "ferrite_w97_ple_conv_inject_bf16_spec_batched"
        | "ferrite_w97_attn_usel_gqa8_i8_paged" => 256,
        "ferrite_wmma_moe_i8_16x16x16"
        | "ferrite_wmma_fp8_gemm_64cu"
        | "ferrite_wmma_moe_trellis_u4_i8"
        | "ferrite_wmma_moe_w4nl_down_i8"
        | "ferrite_wmma_moe_trellis_grouped_m16"
        | "ferrite_wmma_moe_w4nl_down_grouped_m16" => 128,
        // Wave 11: QSA decode launched 4-wave (128 threads) so one token's
        // 16 query-head blocks spread 64 waves across the 64 CUs.
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8"
        | "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
        | "ferrite_w81_hc_down_inj_fp8_wmma_lds"
        | "ferrite_w81_gdn_prefill_splitv"
        | "ferrite_w81_gdn_wy_prep_c64"
        | "ferrite_w81_gdn_wy_kkt_c64"
        | "ferrite_w81_moe_dotrun_gu_kw1"
        | "ferrite_w81_moe_dotrun_gu_kw1_pf"
        | "ferrite_w82_moe_dotrun_gu_m64"
        | "ferrite_w82_moe_dotrun_dn_m64"
        | "ferrite_w83_moe_dotrun_gu_m128"
        | "ferrite_w83_moe_dotrun_dn_m128"
        | "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
        | "ferrite_w84_moe_dotrun_gu_m64_split_bf16"
        | "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8"
        | "ferrite_w84_moe_dotrun_dn_m128_atomic"
        | "ferrite_w84_moe_dotrun_dn_m64_atomic"
        | "ferrite_w85_moe_dotrun_dn_m128_bf16"
        | "ferrite_w85_moe_dotrun_dn_m64_bf16"
        | "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
        | "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
        | "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic"
        | "ferrite_w83_dense_bf16_proj_wmma_t32"
        | "ferrite_w83_qsa_qk_proj_bf16_wmma_t64"
        | "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
        | "ferrite_qsa_index_bkey_update_bf16"
        | "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"
        | "ferrite_w92_qsa_score_pages_bf16_wmma_m64"
        | "ferrite_w92_pk_moe_u4_lowt"
        | "ferrite_w92_moe_dotrun_gate_up"
        | "ferrite_w92_moe_dotrun_down"
        // Wave 97 / v0.2: shared dynamic paged QSA indexer & 4-wave attention (128 threads).
        | "ferrite_w97_qsa_index_bkey_update_paged_bf16"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64"
        | "ferrite_w97_attn_qsa_splitkv4_i8_paged"
        | "ferrite_w97_attn_qsa_pair_splitkv_i8_paged"
        | "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged" => 128,
        "ferrite_w83_attn_qsa_pair_splitkv_combine" => 64,
        "ferrite_w86_hc_enter_broadcast_bf16"
        | "ferrite_w97_attn_qsa_exact_i8_paged"
        | "ferrite_w97_attn_qsa_pair_i8_lds_paged"
        | "ferrite_w97_attn_usel_fallback_pair_i8_paged" => 32,
        _ => 32,
    }
}

/// Plan kernel name -> manifest entry point. The compiled plan names the LM
/// head by weight variant (`lm_head_bf16` / `lm_head_i4`,
/// `forward_plan.rs`); the manifest exposes the two compiled LM-head
/// kernels (`ferrite_lm_head.hip`: i8 GEMV + on-card argmax, and the w4nl
/// 4-bit variant). Every other plan name IS its manifest name.
pub(crate) fn manifest_kernel_name(plan_kernel: &str) -> &str {
    match plan_kernel {
        "lm_head_bf16" => "ferrite_lm_head_i8_argmax",
        "lm_head_i4" => "ferrite_lm_head_w4_vocab",
        other => other,
    }
}

/// Wave 27A: the five GPU PLE seam launches (the gather H2D host step is
/// skipped by every exact dispatch loop; this predicate identifies the GPU
/// steps the CPU reference seam strips from Stage 1).
pub(crate) fn is_ple_gpu_phase(phase: PlanPhase) -> bool {
    matches!(
        phase,
        PlanPhase::ExactPleQuant
            | PlanPhase::ExactPleKeyProj
            | PlanPhase::ExactPleValueProj
            | PlanPhase::ExactPleGate
            | PlanPhase::ExactPleConvInject
    )
}

/// Slice-A placeholder quad: control slot, PLE slice, batch width, step
/// index. Kept for phases with no plane of their own and for backends
/// built without [`Gfx1201LiveBackend::new_with_bindings`].
fn push_placeholder(
    args: &mut KernelArgs,
    control_dev: u64,
    ple_dev: u64,
    batch_t: usize,
    steps: u64,
) {
    args.push(control_dev);
    args.push(ple_dev);
    args.push(batch_t as u32);
    args.push(steps as u32);
}

/// Pack the per-phase kernel arguments for one dispatched
/// [`KernelStep`] (Wave 5 Slice B).
///
/// Strict invariant (AGENTS.md §2.4): every `kernelParams[i]` slot
/// points at the *address of* an argument value — [`KernelArgs::push`]
/// stores the value and `as_param_ptrs` materializes pointers into the
/// arg storage, never a bare device-pointer value.
///
/// With both startup pieces present, each layer phase packs its real
/// device pointers (HC stream, int8 norm planes, GDN ping/pong state,
/// router ids, MoE mid planes, the layer's weight base, the control
/// slot); phases with no plane of their own (LM head, DFlash2 verify,
/// step advance) keep the Slice-A placeholder quad. A backend without
/// scratch/bindings keeps the quad for every step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_phase_args(
    args: &mut KernelArgs,
    step: &KernelStep,
    batch_t: usize,
    control_dev: u64,
    ple_dev: u64,
    arena_base: u64,
    steps: u64,
    scratch: Option<&ActivationScratchLayout>,
    bindings: Option<&ModelWeightBindings>,
) {
    let (Some(scratch), Some(bindings)) = (scratch, bindings) else {
        push_placeholder(args, control_dev, ple_dev, batch_t, steps);
        return;
    };
    // Slice device pointer: arena base + the carved byte offset.
    let ptr = |s: &VramSlice| arena_base + s.byte_offset as u64;
    let t = batch_t.max(1);
    // Wave 8 Slice B: the persistent FP8 WMMA trunk projection carries no
    // plan phase of its own (the 212 tape has no fp8-gemm step); when the
    // live loop dispatches it (`use_fp8_trunk_wmma`), pack its exact
    // 8-arg list from `ferrite_wmma_fp8_gemm.hip`: w_fp8, x_fp8, x_scales,
    // w_scales, out, n_tokens, k_dim, n_dim.
    if step.kernel == "ferrite_wmma_fp8_gemm_64cu" {
        args.push(ptr(&scratch.hc_stream_4x2048)); // w_fp8 (fragment-order A plane)
        args.push(ptr(&scratch.norm_i8)); // x_fp8 (E4M3 activations)
        args.push(ptr(&scratch.norm_scales)); // x_scales (per-128-K)
        args.push(ptr(&scratch.router_weights)); // w_scales (per-16-row tiles)
        args.push(ptr(&scratch.moe_accum_f32)); // out (feature-major f32)
        args.push(t as u32); // n_tokens
        args.push(2048u32); // k_dim
        args.push(2048u32); // n_dim
        return;
    }
    // Wave 14 Slice C: GDN short conv (`ferrite_gdn_conv_scan.hip`): ctrl,
    // x_ring, w_bf16, bias, out_bf16, n_channels, max_spec — 7 args. The
    // conv weights ride the layer's GDN block (`ssm_conv1d`); Wave 19: the
    // bias arg is the dedicated zeroed `gdn_conv_bias` scratch plane (the
    // live `.rad` `ssm_dt.bias` is only 64 B while the kernel reads 24 KiB).
    // The ring/output planes are Wave 14 startup carves.
    let layer = step.layer.and_then(|l| bindings.layers.get(l).copied());
    if step.kernel == "ferrite_gdn_conv1d_silu" {
        if let Some(gdn) = layer.and_then(|l| l.gdn) {
            args.push(control_dev); // ctrl (batch_tokens gates the rows)
            args.push(ptr(&scratch.gdn_conv_ring)); // x_ring [3+max_spec, ch]
            args.push(gdn.ssm_conv1d); // w_bf16 [4, ch]
            // Wave 19: the live `.rad` carries `ssm_dt.bias` as a 64 B
            // plane, but the kernel reads one f32 per channel (24 KiB);
            // the dedicated zeroed scratch plane keeps the bias read in
            // bounds and preserves the zero-bias container semantics.
            args.push(ptr(&scratch.gdn_conv_bias)); // bias [ch] (zeroed plane)
            args.push(ptr(&scratch.gdn_conv_out)); // out_bf16 [T, ch]
            args.push(GDN_CONV_CHANNELS as u32); // n_channels
            args.push(GDN_CONV_MAX_SPEC as u32); // max_spec (ring = 3 + it)
        } else {
            push_placeholder(args, control_dev, ple_dev, batch_t, steps);
        }
        return;
    }
    // Wave 14 Slice C: fused QK-norm + partial NeoX RoPE + paged KV store
    // (`ferrite_qknorm_rope_kv.hip`, i8 and i4r variants share the 17-arg
    // shape): q_bf16, k_bf16, v_bf16, q_w_bf16, k_w_bf16, cos_plane,
    // sin_plane, positions, q_out_bf16, k_pages, k_scales, v_pages,
    // v_scales, slot_to_page, eps, n_q_heads, n_kv_heads. The q/k/v ride
    // the qkv_bf16 segments (the pool planes are oversized for the 2-head
    // KV width; reads stay in bounds); the normed q is written back in
    // place. The QSA block carries the per-head RMSNorm planes.
    if step.kernel == "ferrite_qknorm_rope_kv_store_i8"
        || step.kernel == "ferrite_qknorm_rope_kv_store_i4r"
    {
        if let Some(qsa) = layer.and_then(|l| l.qsa) {
            let qkv = ptr(&scratch.qkv_bf16);
            let seg = (t * 16 * 256 * 2) as u64;
            args.push(qkv); // q_bf16 [T, 16, 256]
            args.push(qkv + 2 * seg); // k_bf16 (k segment)
            args.push(qkv + 3 * seg); // v_bf16 (v segment)
            args.push(qsa.attn_q_norm); // q_w_bf16 [256]
            args.push(qsa.attn_k_norm); // k_w_bf16 [256]
            args.push(ptr(&scratch.qsa_rope_cos)); // cos_plane
            args.push(ptr(&scratch.qsa_rope_sin)); // sin_plane
            args.push(ptr(&scratch.qsa_positions)); // positions [T]
            args.push(qkv); // q_out_bf16 (in place over the q segment)
            args.push(ptr(&scratch.qsa_k_pages)); // k pages
            args.push(ptr(&scratch.qsa_k_scales)); // k scales
            args.push(ptr(&scratch.qsa_v_pages)); // v pages
            args.push(ptr(&scratch.qsa_v_scales)); // v scales
            args.push(ptr(&scratch.qsa_slot_to_page)); // slot_to_page [T]
            args.push(1e-5f32); // eps
            args.push(QSA_NORM_Q_HEADS as u32); // n_q_heads
            args.push(QSA_NORM_KV_HEADS as u32); // n_kv_heads
        } else {
            push_placeholder(args, control_dev, ple_dev, batch_t, steps);
        }
        return;
    }
    match step.phase {
        PlanPhase::HcRead => {
            // ferrite_hc_read_rmsnorm_had_i8: res_bf16, hc_alpha, eps,
            // out_i8, out_scales.
            if let Some(l) = layer {
                args.push(ptr(&scratch.hc_stream_4x2048));
                args.push(l.hc_alpha);
                args.push(1e-5f32);
                args.push(ptr(&scratch.norm_i8));
                args.push(ptr(&scratch.norm_scales));
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::GdnRecurrent => {
            // ferrite_gdn_recurrent_k128_v128 (ferrite_gdn_recurrent.hip): ctrl,
            // q_bf16, k_bf16, v_bf16, alpha_raw, beta_raw, ssm_a,
            // state_ping, state_pong, out_bf16, n_k_heads, n_v_heads —
            // EXACTLY 12 args (Wave 18: the old 11-arg pack made HIP read
            // kernelParams[11] out of bounds -> host SIGSEGV).
            if let Some(l) = layer {
                let qkv = ptr(&scratch.qkv_bf16);
                // qkv_bf16 segments (carved in layer_bindings.rs):
                // q | gate | k | v, each [T, 16, 256] BF16 — the pinned
                // Qwen4-35B-A3B head geometry (n_heads = n_k_heads =
                // n_v_heads = 16, head_dim 256).
                let seg = (t * 16 * 256 * 2) as u64;
                args.push(control_dev); // ctrl
                args.push(qkv); // q_bf16
                args.push(qkv + seg); // k_bf16
                args.push(qkv + 2 * seg); // v_bf16
                args.push(qkv + 3 * seg); // alpha_raw (slot plane)
                args.push(qkv + 3 * seg); // beta_raw
                // ssm_a: the GDN block's decay plane (attn_or_gdn_w
                // fallback keeps the pointer bound on QSA-schedule twins).
                args.push(l.gdn.map(|g| g.ssm_a_log).unwrap_or(l.attn_or_gdn_w));
                args.push(ptr(&scratch.gdn_state_ping));
                args.push(ptr(&scratch.gdn_state_pong));
                args.push(qkv); // out_bf16 (decode reuses the q plane)
                // Wave 20: launch exactly as many V heads as the state
                // planes were carved for (never a hardcoded constant that
                // can overflow the slice); n_k stays at the [T, 16, 256]
                // q/k segment geometry.
                args.push(16u32); // n_k_heads
                args.push(gdn_state_heads(scratch)); // n_v_heads == carved planes
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::QsaAttention => {
            // ferrite_attn_qsa_decode_h256_gqa8_bs4_i8
            // (ferrite_attn_qsa_decode.hip): q_bf16, qg_bf16, k_pages_i8,
            // k_scales, v_pages_i8, v_scales, selected_pages,
            // num_sel_pages, out_i8, out_scales, attn_scale — EXACTLY 11
            // args (Wave 18: the old 9-arg pack read two slots OOB).
            if layer.is_some() {
                let qkv = ptr(&scratch.qkv_bf16);
                let seg = (t * 16 * 256 * 2) as u64;
                args.push(qkv); // q_bf16 [T, 16, 256]
                args.push(qkv + seg); // qg_bf16 (output gate half)
                args.push(ptr(&scratch.qsa_k_pages)); // k_pages_i8
                args.push(ptr(&scratch.qsa_k_scales)); // k_scales
                args.push(ptr(&scratch.qsa_v_pages)); // v_pages_i8
                args.push(ptr(&scratch.qsa_v_scales)); // v_scales
                args.push(ptr(&scratch.qsa_selected_pages)); // selected_pages [T, 512]
                args.push(ptr(&scratch.qsa_num_sel_pages)); // num_sel_pages [T]
                args.push(ptr(&scratch.norm_i8)); // out_i8
                args.push(ptr(&scratch.norm_scales)); // out_scales
                args.push(0.0625f32); // attn_scale = 1 / sqrt(head_dim 256)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::Router => {
            // ferrite_router_topk8_fused: hidden_bf16, router_w,
            // out_expert_ids, out_expert_weights, hidden_size.
            if let Some(l) = layer {
                args.push(ptr(&scratch.hc_stream_4x2048)); // hidden_bf16
                args.push(l.router_w);
                args.push(ptr(&scratch.router_ids));
                args.push(ptr(&scratch.router_weights));
                args.push(2048u32); // hidden_size
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::MoeGateUp => {
            // Wave 12/14: ferrite_wmma_moe_trellis_grouped_m16
            // (`ferrite_wmma_moe_grouped.hip`): x_i8, x_scales, trellis,
            // row_scales, grp_exp_ids, grp_counts, grp_tok_ids,
            // grp_out_slots, out_i8, out_scales, k_dim, inter_dim — 12
            // args, all real (zero-alloc descriptors are startup carves).
            if step.kernel == "ferrite_wmma_moe_trellis_grouped_m16" {
                if let Some(l) = layer {
                    args.push(ptr(&scratch.norm_i8)); // x_i8 [T, k_dim]
                    args.push(ptr(&scratch.norm_scales)); // x_scales
                    args.push(l.moe_gate_up_base); // trellis (expert-major)
                    // Wave 17: the EXACT device scale table when the .rad
                    // bindings carry one (relaid block base otherwise).
                    args.push(bindings.scale_addr_or_fallback(l.moe_gate_up_base, l.moe_gate_up_base)); // row_scales
                    args.push(ptr(&scratch.grp_exp_ids));
                    args.push(ptr(&scratch.grp_counts));
                    args.push(ptr(&scratch.grp_tok_ids));
                    args.push(ptr(&scratch.grp_out_slots));
                    args.push(ptr(&scratch.moe_mid_i8)); // out_i8
                    args.push(ptr(&scratch.moe_mid_scales)); // out_scales
                    args.push(2048u32); // k_dim
                    args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
                } else {
                    push_placeholder(args, control_dev, ple_dev, batch_t, steps);
                }
                return;
            }
            // ferrite_wmma_moe_trellis_u4_i8 (Wave 6, `ferrite_wmma_fp8_gemm.hip`):
            // x_i8, x_scales, trellis, row_scales, slot_exp_ids,
            // slot_tok_ids, out_i8, out_scales, k_dim, inter_dim — 10 args.
            // The 4-bit trellis bitstreams and the per-row weight scales
            // ride the same relaid-out `moe_gate_up_base` block as the
            // scalar kernel's trellis planes.
            if step.kernel == "ferrite_wmma_moe_trellis_u4_i8" {
                if let Some(l) = layer {
                    args.push(ptr(&scratch.norm_i8)); // x_i8 (fragment-order i8 A operand)
                    args.push(ptr(&scratch.norm_scales)); // x_scales
                    args.push(l.moe_gate_up_base); // trellis (packed u4 bitstreams)
                    // Wave 17: exact device row_scales table (base otherwise).
                    args.push(bindings.scale_addr_or_fallback(l.moe_gate_up_base, l.moe_gate_up_base)); // row_scales
                    args.push(ptr(&scratch.router_ids)); // slot_exp_ids
                    args.push(ptr(&scratch.slot_tok_ids)); // slot_tok_ids (Wave 18: u32 token plane)
                    args.push(ptr(&scratch.moe_mid_i8)); // out_i8 (SiLU(gate)*up, quantized)
                    args.push(ptr(&scratch.moe_mid_scales)); // out_scales
                    args.push(2048u32); // k_dim
                    args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
                } else {
                    push_placeholder(args, control_dev, ple_dev, batch_t, steps);
                }
                return;
            }
            // ferrite_moe_iqr_gate_up_silu_had_i8: x_i8, x_scales,
            // trellis_gate, trellis_up, row scales, slot ids/toks,
            // out_i8, out_scales, k_dim, inter_dim.
            if let Some(l) = layer {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(l.moe_gate_up_base); // trellis_gate (expert 0 base)
                args.push(l.moe_gate_up_base); // trellis_up (same relaid block)
                // Wave 17: both row-scale slots take the bound device
                // scale table (relaid block base otherwise).
                let row_scales =
                    bindings.scale_addr_or_fallback(l.moe_gate_up_base, l.moe_gate_up_base);
                args.push(row_scales); // row_scale_gate
                args.push(row_scales); // row_scale_up
                args.push(ptr(&scratch.router_ids)); // slot_exp_ids
                args.push(ptr(&scratch.slot_tok_ids)); // slot_tok_ids (Wave 18: u32 token plane)
                args.push(ptr(&scratch.moe_mid_i8)); // out_i8
                args.push(ptr(&scratch.moe_mid_scales)); // out_scales
                args.push(2048u32); // k_dim
                args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::MoeDown => {
            // Wave 12/14: ferrite_wmma_moe_w4nl_down_grouped_m16
            // (`ferrite_wmma_moe_grouped.hip`): mid_i8, mid_scales, w4_codes,
            // w4_e4m3_sc, grp_exp_ids, grp_counts, grp_in_slots,
            // grp_tok_ids, grp_weights, out_accum_f32, hidden_dim,
            // inter_dim — 12 args.
            if step.kernel == "ferrite_wmma_moe_w4nl_down_grouped_m16" {
                if let Some(l) = layer {
                    args.push(ptr(&scratch.moe_mid_i8)); // mid_i8
                    args.push(ptr(&scratch.moe_mid_scales)); // mid_scales
                    args.push(l.moe_down_base); // w4_codes (expert-major)
                    // Wave 17: exact device E4M3 scale table (base otherwise).
                    args.push(bindings.scale_addr_or_fallback(l.moe_down_base, l.moe_down_base)); // w4_e4m3_sc
                    args.push(ptr(&scratch.grp_exp_ids));
                    args.push(ptr(&scratch.grp_counts));
                    args.push(ptr(&scratch.grp_in_slots));
                    args.push(ptr(&scratch.grp_tok_ids));
                    args.push(ptr(&scratch.grp_weights));
                    args.push(ptr(&scratch.moe_accum_f32)); // out_accum_f32
                    args.push(MOE_DOWN_HIDDEN); // hidden_dim (2048)
                    args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
                } else {
                    push_placeholder(args, control_dev, ple_dev, batch_t, steps);
                }
                return;
            }
            // ferrite_wmma_moe_w4nl_down_i8 (Wave 7, `ferrite_wmma_moe_down.hip`):
            // mid_i8, mid_scales, w4_codes, w4_e4m3_sc, slot_exp_ids,
            // slot_weights, slot_tok_ids, out_accum_f32, hidden_dim,
            // inter_dim — 10 args (the scalar twin has 8; the WMMA kernel
            // folds the exact group scales on-card).
            if step.kernel == "ferrite_wmma_moe_w4nl_down_i8" {
                if let Some(l) = layer {
                    args.push(ptr(&scratch.moe_mid_i8));
                    args.push(ptr(&scratch.moe_mid_scales));
                    args.push(l.moe_down_base); // w4_codes (expert 0 base)
                    // Wave 17: exact device E4M3 scale table (base otherwise).
                    args.push(bindings.scale_addr_or_fallback(l.moe_down_base, l.moe_down_base)); // w4_e4m3_sc
                    args.push(ptr(&scratch.router_ids)); // slot_exp_ids
                    args.push(ptr(&scratch.router_weights)); // slot_weights
                    args.push(ptr(&scratch.slot_tok_ids)); // slot_tok_ids (Wave 18: u32 token plane)
                    args.push(ptr(&scratch.moe_accum_f32));
                    args.push(MOE_DOWN_HIDDEN); // hidden_dim (2048)
                    args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
                } else {
                    push_placeholder(args, control_dev, ple_dev, batch_t, steps);
                }
                return;
            }
            // ferrite_moe_w4nl_down_i8 (ferrite_moe_iqr_fused.hip): mid_i8,
            // mid_scales, w4_codes, w4_e4m3_sc, slot_exp_ids,
            // slot_weights, slot_tok_ids, out_accum_f32, hidden_dim,
            // inter_dim — EXACTLY 10 args (Wave 18: the old 8-arg pack
            // left the two dim args OOB).
            if let Some(l) = layer {
                args.push(ptr(&scratch.moe_mid_i8));
                args.push(ptr(&scratch.moe_mid_scales));
                args.push(l.moe_down_base); // w4_codes (expert 0 base)
                // Wave 17: exact device E4M3 scale table (base otherwise).
                args.push(bindings.scale_addr_or_fallback(l.moe_down_base, l.moe_down_base)); // w4_e4m3_sc
                args.push(ptr(&scratch.router_ids)); // slot_exp_ids
                args.push(ptr(&scratch.router_weights)); // slot_weights
                args.push(ptr(&scratch.slot_tok_ids)); // slot_tok_ids (Wave 18: u32 token plane)
                args.push(ptr(&scratch.moe_accum_f32));
                args.push(MOE_DOWN_HIDDEN); // hidden_dim (2048)
                args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        // -- Wave 16 Slice A: the full-trunk dense projections and HC ops.
        // Affine i8 dense projection (`ferrite_dense_trunk.hip`
        // `ferrite_dense_i8_proj_bf16`): x_i8, x_scales, w_i8,
        // w_scales_bf16, out_bf16, k_dim, out_dim — 7 args. The per-128-K
        // weight scales ride the same relaid-out block as the i8 codes
        // (the MoE trellis convention), so `w_i8` and `w_scales_bf16`
        // carry the same bound plane base.
        PlanPhase::GdnInProj => {
            // ssm_inz [6144, 2048]: normalized i8 activations -> GDN
            // q/k/v, written into the qkv_bf16 q segment.
            if let Some(gdn) = layer.and_then(|l| l.gdn) {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(gdn.ssm_inz); // w_i8
                // Wave 17: exact device scale table for ssm_inz (base otherwise).
                args.push(bindings.scale_addr_or_fallback(gdn.ssm_inz, gdn.ssm_inz)); // w_scales_bf16
                args.push(ptr(&scratch.qkv_bf16)); // out_bf16 (q segment)
                args.push(2048u32); // k_dim
                args.push(GDN_CONV_CHANNELS as u32); // out_dim (6144)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::GdnOutProj => {
            // ssm_out [2048, 4096]: recurrent y (i8 layout, k_dim 4096)
            // -> hidden, written back over the qkv_bf16 q segment (the
            // recurrent output plane twin).
            if let Some(gdn) = layer.and_then(|l| l.gdn) {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(gdn.ssm_out); // w_i8
                // Wave 17: exact device scale table for ssm_out (base otherwise).
                args.push(bindings.scale_addr_or_fallback(gdn.ssm_out, gdn.ssm_out)); // w_scales_bf16
                args.push(ptr(&scratch.qkv_bf16)); // out_bf16
                args.push(4096u32); // k_dim
                args.push(MOE_DOWN_HIDDEN); // out_dim (2048)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::QsaQkvProj => {
            // attn_qg [8192, 2048] (q 4096 + output gate 4096) -> the
            // qkv_bf16 q + gate segments. k/v ride their own segments
            // (attn_k / attn_v [512, 2048] land with the paged-KV manager).
            if let Some(qsa) = layer.and_then(|l| l.qsa) {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(qsa.attn_qg); // w_i8
                // Wave 17: exact device scale table for attn_qg (base otherwise).
                args.push(bindings.scale_addr_or_fallback(qsa.attn_qg, qsa.attn_qg)); // w_scales_bf16
                args.push(ptr(&scratch.qkv_bf16)); // out_bf16 (q segment)
                args.push(2048u32); // k_dim
                args.push(QSA_QG_OUT_DIM); // out_dim (8192)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::QsaOutProj => {
            // attn_output [2048, 4096]: attention head-concat output
            // (k_dim 4096 = 16 heads x 256) -> hidden.
            if let Some(qsa) = layer.and_then(|l| l.qsa) {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(qsa.attn_output); // w_i8
                // Wave 17: exact device scale table for attn_output (base otherwise).
                args.push(bindings.scale_addr_or_fallback(qsa.attn_output, qsa.attn_output)); // w_scales_bf16
                args.push(ptr(&scratch.qkv_bf16)); // out_bf16
                args.push(4096u32); // k_dim
                args.push(MOE_DOWN_HIDDEN); // out_dim (2048)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        // 4-branch HC write-back (`ferrite_hc_norm_quant.hip`
        // `ferrite_hc_write_residual`): res_bf16, y_bf16, hc_beta, hidden_dim
        // — 4 args; grid (16, T), block 32.
        PlanPhase::HcWriteAttn => {
            if let Some(l) = layer {
                args.push(ptr(&scratch.hc_stream_4x2048)); // res_bf16 (in place)
                args.push(ptr(&scratch.qkv_bf16)); // y_bf16 (attention out)
                args.push(l.hc.attn_hc_up); // hc_beta write gains
                args.push(MOE_DOWN_HIDDEN); // hidden_dim (2048)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        // Wave 17: ferrite_hc_write_residual_f32 (5 args): res_bf16, y_a_f32 (routed
        // MoE down accum), y_b_f32 (shared-expert down f32 in qkv_bf16 scratch),
        // hc_beta, hidden_dim — sums both f32 sources on-GPU with zero overwrite.
        PlanPhase::HcWriteFfn => {
            if let Some(l) = layer {
                args.push(ptr(&scratch.hc_stream_4x2048)); // res_bf16 (in place)
                args.push(ptr(&scratch.moe_accum_f32)); // y_a_f32 (routed MoE down)
                args.push(ptr(&scratch.qkv_bf16)); // y_b_f32 (shared-expert down, dead during FFN)
                args.push(l.hc.ffn_hc_up); // hc_beta write gains
                args.push(MOE_DOWN_HIDDEN); // hidden_dim (2048)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::HcReadFfn => {
            // FFN-block read: same fused kernel as HcRead with the FFN
            // HC planes (ferrite_hc_read_rmsnorm_had_i8: res_bf16, hc_alpha,
            // eps, out_i8, out_scales — 5 args).
            if let Some(l) = layer {
                args.push(ptr(&scratch.hc_stream_4x2048));
                args.push(l.hc.ffn_hc_inject);
                args.push(1e-5f32);
                args.push(ptr(&scratch.norm_i8));
                args.push(ptr(&scratch.norm_scales));
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::SharedExpGateUp => {
            // ferrite_shexp_i8_gate_up_silu_had (9 args): x_i8, x_scales,
            // w_gate_up_i8, ws_gate_up_bf16, shexp_gate_scalar, out_i8,
            // out_scales, k_dim, inter_dim. The gate scalar is the
            // `ffn_gate_shexp` [1, 2048] BF16 plane; the fused kernel
            // reads it per token (the live sigmoid lands with the kernel
            // pre-pass). Output lands in the shared-expert half of the
            // MoE mid plane (routed slots occupy the first T * top_k).
            if let Some(l) = layer {
                args.push(ptr(&scratch.norm_i8)); // x_i8
                args.push(ptr(&scratch.norm_scales)); // x_scales
                args.push(l.shared_exp_w); // w_gate_up_i8
                // Wave 17: exact device scale table for the shared expert
                // gate_up (relaid block base otherwise).
                args.push(bindings.scale_addr_or_fallback(l.shared_exp_w, l.shared_exp_w)); // ws_gate_up_bf16
                args.push(l.ffn_gate_shexp); // shexp_gate_scalar
                args.push(ptr(&scratch.moe_mid_i8) + (t * crate::scheduler::MOE_TOP_K * 512) as u64); // out_i8 (shared slot)
                args.push(ptr(&scratch.moe_mid_scales) + (t * crate::scheduler::MOE_TOP_K * 16) as u64); // out_scales (4 f32 per slot)
                args.push(2048u32); // k_dim
                args.push(512u32); // inter_dim (MOE_INTER_DIM twin)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::SharedExpDown => {
            // ferrite_dense_bf16_proj (5 args): x_bf16, w_bf16, out_f32,
            // k_dim, out_dim. ffn_down_shexp [2048, 512]: writes into
            // qkv_bf16 scratch (dead during FFN, >= T*2048*4 B) so it does
            // not overwrite moe_accum_f32 before HcWriteFfn sums both.
            if let Some(l) = layer {
                args.push(ptr(&scratch.moe_mid_i8) + (t * crate::scheduler::MOE_TOP_K * 512) as u64); // x_bf16 (shared mid)
                args.push(l.ffn_down_shexp); // w_bf16
                args.push(ptr(&scratch.qkv_bf16)); // out_f32 (shared-expert f32 buffer)
                args.push(512u32); // k_dim
                args.push(MOE_DOWN_HIDDEN); // out_dim (2048)
            } else {
                push_placeholder(args, control_dev, ple_dev, batch_t, steps);
            }
        }
        PlanPhase::FinalNorm => {
            // Final 4-branch HC collapse + RMSNorm + FWHT + i8 quant:
            // the same 5-arg fused read with the global output planes
            // (hc_alpha slot = output_hc_up collapse gains; the
            // `output_hc_norm` weight plane lands with the norm-weighted
            // kernel variant).
            args.push(ptr(&scratch.hc_stream_4x2048)); // res_bf16
            args.push(bindings.output_hc_up); // hc_alpha (collapse gains)
            args.push(1e-5f32); // eps
            args.push(ptr(&scratch.norm_i8)); // out_i8
            args.push(ptr(&scratch.norm_scales)); // out_scales
        }
        PlanPhase::LmHead => {
            // ferrite_lm_head_i8_argmax / ferrite_lm_head_w4_vocab (8 args):
            // x_i8, x_scales, w_codes, w_scales, partial_max_logit,
            // partial_argmax_id, hidden, vocab. Wave 16: the FinalNorm
            // collapsed i8 activations feed the bound `output.weight`
            // plane (scales ride the same relaid block) and the stage-1
            // partials land in the frozen readback planes.
            args.push(ptr(&scratch.norm_i8)); // x_i8
            args.push(ptr(&scratch.norm_scales)); // x_scales
            args.push(bindings.lm_head); // w_i8 / w4_codes
            // Wave 17: exact device scale table for output.weight (same
            // relaid block base otherwise).
            args.push(bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head)); // w_scales
            args.push(ptr(&scratch.lm_head_logits)); // partial_max_logit
            args.push(ptr(&scratch.lm_head_ids)); // partial_argmax_id
            args.push(MOE_DOWN_HIDDEN); // hidden (2048)
            args.push(PINNED_VOCAB_SIZE); // vocab (248,077)
        }
        // -- Wave 18: the DFlash2 verify block + step advance pack their
        // exact .hip arg lists (the old placeholder quad made HIP read
        // kernelParams OOB inside hipModuleLaunchKernel).
        PlanPhase::DflashTapGather => {
            // ferrite_dflash2_tap_gather (ferrite_dflash2.hip): src_layer_bf16,
            // dst_dfsrc_bf16, tap_idx, n_taps, hidden_size, n_tokens —
            // 6 args. The 5 tape taps are the consecutive tap-gather
            // steps, so the tap index is the ordinal modulo the tap count.
            let dfsrc = ptr(&scratch.dfsrc_taps);
            args.push(ptr(&scratch.hc_stream_4x2048)); // src_layer_bf16
            args.push(dfsrc); // dst_dfsrc_bf16 [T, 5, hidden]
            args.push((step.ordinal % 5) as u32); // tap_idx 0..4
            args.push(5u32); // n_taps (pinned dflash2_layers)
            args.push(MOE_DOWN_HIDDEN); // hidden_size (2048)
            args.push(t as u32); // n_tokens
        }
        PlanPhase::DflashCoupleVerify => {
            // ferrite_dflash2_couple_verify (ferrite_dflash2.hip): draft_ids,
            // draft_probs, target_argmax, target_probs, rng_uniform,
            // out_tokens, out_accepted_count, n_draft, greedy_mode —
            // 9 args on non-overlapping 256 B lanes of dflash_scratch.
            let base = ptr(&scratch.dflash_scratch);
            args.push(base); // draft_ids
            args.push(base + 256); // draft_probs
            args.push(base + 512); // target_argmax
            args.push(base + 768); // target_probs
            args.push(base + 1024); // rng_uniform
            args.push(base + 1280); // out_tokens
            args.push(base + 1536); // out_accepted_count
            args.push(0u32); // n_draft
            args.push(1u32); // greedy_mode
        }
        PlanPhase::StepAdvance => {
            // ferrite_step_advance_v1 (ferrite_step_advance.hip): ctrl,
            // draft_tokens, target_tokens, committed_tokens, seq_idx —
            // 5 args.
            let base = ptr(&scratch.dflash_scratch);
            args.push(control_dev); // ctrl
            args.push(base); // draft_tokens
            args.push(base + 512); // target_tokens
            args.push(base + 1792); // committed_tokens
            args.push(0u32); // seq_idx
        }
        PlanPhase::LoraSideBranch => {
            // ferrite_lora_side_branch_v1 (ferrite_lora_side_branch.hip):
            // desc, side_base, n_tokens — 3 args. The descriptor slot at
            // step.ordinal carries the per-module plane offsets + the
            // rank/alpha geometry; the startup zero-fill reads rank == 0,
            // so the kernel stays inert until the adapter upload path
            // fills the slot (the idle path never dispatches it at all).
            let lora = &scratch.lora_side_branch;
            let base = ptr(lora);
            args.push(base + (step.ordinal * LORA_DESC_SLOT_BYTES) as u64);
            args.push(base);
            args.push(t as u32);
        }
        // The host/H2D phases keep the Slice-A placeholder quad.
        // Wave 16 Slice A wired every trunk phase above with real bound
        // addresses (zero placeholder fallbacks when scratch + bindings +
        // the layer block are present).
        _ => push_placeholder(args, control_dev, ple_dev, batch_t, steps),
    }
}

// ---------------------------------------------------------------------------
// Wave 24B — exact-trunk launch geometry + argument packing
// ---------------------------------------------------------------------------

/// Wave 30A: the five batched dense companions (T_TILE = 8). The exact tape
/// routes the dense-trunk + LM-head phases to these at `batch_tokens >= 2`
/// (forward_plan.rs); every one launches 256 threads and carries `grid.y =
/// ceil(T / 8)` with a trailing `t_total` argument.
pub(crate) fn is_batched_dense_kernel(kernel: &str) -> bool {
    matches!(
        kernel,
        "ferrite_dense_i8_proj_bf16_batched"
            | "ferrite_dense_i8_proj_f32_batched"
            // Wave 39C: the pre-38C scalar sudot4 bf16 twin (T_TILE = 8,
            // trailing t_total) — routed for the out_dim 512 phases at
            // every batched width and the out_dim 2048 phases at T <= 8.
            | "ferrite_dense_i8_proj_bf16_batched_scalar"
            // Wave 39C: the scalar lm_head batched twin (T_TILE = 8,
            // routed for T <= 16 where the adjacent A/B measured it 2.0x
            // faster than the WMMA kernel; the WMMA kernel keeps T > 16).
            | "ferrite_lm_head_i8_argmax_batched_scalar"
            | "ferrite_shexp_i8_gate_up_silu_had_batched"
            // Wave 52A D3: the fused gate+gate_up twin (in-kernel scalar,
            // T_TILE = 16, trailing t_total).
            | "ferrite_shexp_i8_gate_up_silu_had_fused"
            | "ferrite_dense_trellis_u5_proj_bf16_batched"
            // Wave 34A: the TT = 16 trellis twin (grid.y = ceil(T / 16);
            // every other batched companion tiles 8).
            | "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
            // Wave 37A: the unified WMMA trellis twin (grid.y = ceil(T / 16);
            // ONE kernel for the whole T = 2..16 range).
            | "ferrite_dense_trellis_u5_proj_bf16_wmma"
            // Wave 55A: the dual-M-tile twins (grid.y = ceil(T / 32);
            // routed for T > 16, trailing t_total).
            | "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
            // Wave 66A / 67A: unit-tiled SWAR TrellisU5 WMMA twins (`_wmma`
            // tiles 16 tokens for T <= 16 including T=1; `_t32` tiles 32 for
            // T > 16; both carry trailing t_total).
            | "ferrite_w66_trellis_u5_wmma"
            | "ferrite_w66_trellis_u5_wmma_t32"
            // Wave 81 Phase 2: T_TILE = 64 wide-prefill dense i8 & TrellisU5 WMMA twins.
            | "ferrite_w81_dense_i8_proj_bf16_t64"
            | "ferrite_w81_dense_i8_proj_f32_t64"
            | "ferrite_w81_trellis_u5_wmma_t64"
            // Wave 83: T_TILE = 128 dense i8 / rowscale, T_TILE = 32 ab_proj WMMA,
            // T_TILE = 64 shexp gate_up, and T_TILE = 64 HC down + up WMMA twins.
            | "ferrite_w83_dense_i8_proj_bf16_t128"
            | "ferrite_w83_dense_i8_proj_f32_t128"
            | "ferrite_w83_dense_i8_rowscale_bf16_t128"
            | "ferrite_w88_dense_i8_proj_bf16_t128"
            | "ferrite_w88_dense_i8_proj_f32_t128"
            | "ferrite_w88_dense_i8_rowscale_bf16_t128"
            | "ferrite_w83_dense_bf16_proj_wmma_t32"
            | "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
            | "ferrite_w83_hc_down_inj_fp8_wmma_t64"
            | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
            | "ferrite_lm_head_i8_argmax_batched_t32"
            | "ferrite_lm_head_i8_argmax_batched"
            // Wave 75B: the screened bit-plane LM head pair (T_TILE = 8;
            // grid.y = ceil(T / 8), trailing t_total).
            | "ferrite_lm_head_i8p_screen"
            | "ferrite_lm_head_i8p_exact"
            // Wave 32B: the weight-sharing HC gate companions (T_TILE = 8;
            // grid.y = ceil(T / 8), trailing t_total).
            | "ferrite_hc_down_inj_fp8_batched"
            | "ferrite_hc_up_mix_quant_i8_batched"
            // Wave 51A: the batched BF16 WMMA HC gate twins (M_TILE = 16;
            // grid.y = ceil(T / 16), trailing t_total).
            | "ferrite_hc_down_inj_fp8_wmma"
            | "ferrite_hc_up_mix_quant_i8_wmma"
            // Wave 81 Phase 2: T_TILE = 32 / coalesced-LDS T_TILE = 16 BF16 WMMA HC gate twins.
            | "ferrite_w81_hc_down_inj_fp8_wmma_t32"
            | "ferrite_w81_hc_down_inj_fp8_wmma_lds"
            | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
            // Wave 84: PF2/PF3 HC down+inj (T_TILE=64) and up-mix (T_TILE=128) twins.
            | "ferrite_w84_hc_down_inj_pf2"
            | "ferrite_w84_hc_up_mix_pf3"
            // Wave 85: PF4 fused up-mix + FWHT-128 + quant_i8 (T_TILE=32).
            | "ferrite_w85_hc_up_mix_pf4_quant_i8"
            // Wave 87: Nonorm PF4 fused up-mix + FWHT-128 + quant_i8 (T_TILE=32).
            | "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"
            // Wave 56A leg H: the ticket-coupled fused HC read (the two
            // twins in ONE launch; M_TILE = 16, grid (33, ceil(T/16))).
            | "ferrite_w56_hc_read_fused"
            // Wave 71A: 3-phase fused write+norm+read (BF16 and F32-slots).
            | "ferrite_w71_hc_write_bf16_norm_read_fused"
            | "ferrite_w71_hc_write_f32_norm_read_fused"
            // Wave 75D: MALL prefetch twins of 3-phase fused write+norm+read.
            | "ferrite_w75_hc_write_bf16_norm_read_fused_pf"
            | "ferrite_w75_hc_write_f32_norm_read_fused_pf"
            // Wave 90: 64-CU fused write+norm+read + T<=16 dense i8 WMMA.
            | "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
            | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
            | "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
            // Wave 91: T<=16 WMMA shared-expert pair + BF16 dense proj.
            | "ferrite_w91_shexp_gate_up_silu_wmma_t16"
            | "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
            | "ferrite_w91_dense_bf16_proj_wmma_t16"
    )
}

/// Threads per workgroup for one exact-trunk kernel (from the kernel's
/// `__launch_bounds__`; the parity-bin launches pin every one).
pub(crate) fn exact_kernel_block_threads(kernel: &str) -> c_uint {
    match kernel {
        // Block 512: up_mix_quant (Wave 28A: 16 waves = 8 channels each,
        // one 128-channel block per workgroup) + the exact TrellisU4
        // gate_up (Wave 28A: wave pairs split the K steps in half) + the
        // PLE FWHT quantize (16 waves = the 16 groups of one token row,
        // Wave 26A).
        "ferrite_hc_up_mix_quant_i8" | "ferrite_moe_trellis_u4_gate_up_exact_i8"
         | "ferrite_ple_fwht_quant_i8" => 512,
        // Wave 44A: the fused router re-bodies at 1024 threads (32 waves
        // x 8 experts; the w44a_probe leg R measured 0.67-0.69x at every
        // T = 1/8/16/32, bit-exact). Wave 48A: the fused
        // router+builder twin keeps the same 1024-thread body.
        "ferrite_router_topk8_fused"
        | "ferrite_router_topk8_fused_buildgrp"
        | "ferrite_w84_qsa_select_top512_1024"
        | "ferrite_w92_qsa_select_chunk_top512"
        | "ferrite_w92_qsa_select_wide_sampled" => 1024,
        // Wave 43A: the batched up-mix companion re-bodies as the
        // high-parallelism T_TILE = 4 / 256-thread form (8 waves; the
        // w43a_probe leg 2 A/B measured it 1.26x over the single at
        // T = 32, the c=4 verify width).
        | "ferrite_hc_up_mix_quant_i8_batched"
        // Wave 51A: the batched BF16 WMMA HC gate twins (8 waves; the
        // down twin K-splits the tile across its waves through an 8 KiB
        // sPart partial plane).
        | "ferrite_hc_up_mix_quant_i8_wmma"
        | "ferrite_hc_down_inj_fp8_wmma"
        // Wave 56A leg H: the fused HC read (the two 256-thread twins in
        // ONE ticket-coupled launch; the A half is down_inj_wmma and the
        // B half up_mix_wmma verbatim).
        | "ferrite_w56_hc_read_fused"
        // Wave 71A: 3-phase fused write+norm+read (256 threads).
        | "ferrite_w71_hc_write_bf16_norm_read_fused"
        | "ferrite_w71_hc_write_f32_norm_read_fused"
        // Wave 90: 64-CU 3-phase fused write+norm+read (256 threads).
        | "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
        | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
        // Wave 75D: MALL prefetch HC twins + persistent MoE kernels (256 threads).
        | "ferrite_w75_hc_write_bf16_norm_read_fused_pf"
        | "ferrite_w75_hc_write_f32_norm_read_fused_pf"
        | "ferrite_pk_moe_u4_t8"
        | "ferrite_pk_moe_u4_t8_pf"
        // Wave 30A: the batched shexp gate_up ran 16 waves (8 rows each);
        // Wave 43A re-bodies it as the EXACT INT8 WMMA kernel (T_TILE = 16,
        // 8 waves x 16 rows — the 256-thread form).
        | "ferrite_shexp_i8_gate_up_silu_had_batched"
        // Wave 52A D3: the fused gate+gate_up twin (the same 256-thread
        // WMMA body plus the in-kernel gate phase).
        | "ferrite_shexp_i8_gate_up_silu_had_fused"
        // Block 256: grouped RMSNorm, down_inj (Wave 28A: one row per wave,
        // grid (33, T)), the dense projections, the shared-expert pair, the
        // qknorm/RoPE/KV store, the LM head, the Wave 26A PLE gate +
        // conv-inject kernels, the Wave 29A fused hc-write + grouped
        // RMSNorm twins + the MoE group builder (256 threads = one per
        // expert), and the Wave 30A batched dense companions.
        | "ferrite_hc_grouped_rmsnorm_f32"
        | "ferrite_hc_down_inj_fp8"
        // Wave 32B: the batched down+inject companion keeps the single
        // twin's 256-thread block (8 waves = one row per wave).
        | "ferrite_hc_down_inj_fp8_batched"
        | "ferrite_dense_trellis_u5_proj_bf16"
        | "ferrite_dense_bf16_proj"
        | "ferrite_dense_i8_proj_bf16"
        | "ferrite_dense_i8_proj_f32"
        | "ferrite_shexp_gate_sigmoid_bf16"
        | "ferrite_shexp_i8_gate_up_silu_had"
        | "ferrite_qknorm_rope_kv_store_exact_i8"
        // Tier 3A completion: the exact i4r store twin shares the 256-thread
        // launch contract (one Wave32 per head task).
        | "ferrite_qknorm_rope_kv_store_exact_i4r"
        | "ferrite_ple_gate_bf16"
        | "ferrite_ple_conv_inject_bf16"
        | "ferrite_lm_head_i8_argmax"
        | "ferrite_zero_f32_buf"
        | "ferrite_hc_write_and_grouped_rmsnorm"
        | "ferrite_hc_write_f32_and_grouped_rmsnorm"
        // Wave 32B: the fused slot-fold writer (256 threads; the standalone
        // ferrite_hc_write_residual_f32_tok_slots keeps the 32-thread default).
        | "ferrite_hc_write_f32_and_grouped_rmsnorm_slots"
        | "ferrite_moe_build_groups_m16"
        // Wave 55A D3: the 16-slot-chunk builder twin (256 threads).
        | "ferrite_moe_build_groups_m16_t32"
        // Wave 30A: the batched companions (256 threads, except the shexp
        // gate_up twin which runs 16 waves). Wave 39C: the scalar bf16
        // twin (T_TILE = 8) keeps the 256-thread block.
        | "ferrite_dense_i8_proj_bf16_batched"
        | "ferrite_dense_i8_proj_f32_batched"
        | "ferrite_dense_i8_proj_bf16_batched_scalar"
        | "ferrite_dense_trellis_u5_proj_bf16_batched"
        // Wave 34A: the TT = 16 trellis twin (256 threads).
        | "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
        // Wave 37A: the unified WMMA trellis kernel (256 threads = eight
        // waves; the 8-wave split-K grouped gate_up twin).
        | "ferrite_dense_trellis_u5_proj_bf16_wmma"
        | "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w"
        | "ferrite_lm_head_i8_argmax_batched"
        // Wave 55A: the dual-M-tile (T_TILE = 32) twins (256 threads).
        | "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
        // Wave 66A / 67A: unit-tiled SWAR TrellisU5 WMMA twins (256 threads).
        | "ferrite_w66_trellis_u5_wmma"
        | "ferrite_w66_trellis_u5_wmma_t32"
        | "ferrite_lm_head_i8_argmax_batched_t32"
        // Wave 39C: the scalar lm_head batched twin (256 threads).
        // Wave 42C: the manifest commit kernel IS the zero-replay state
        // gather (block 256, grid (n_gdn, 1, C)).
        // Wave 71B: the fused conv+recurrent+norm_gate_had spec kernel
        // (block 256 = eight Wave32 waves x 16 v-rows = 128 v-rows).
        // Wave 75B: the screened bit-plane LM head pair (256 threads,
        // T_TILE = 8 — the screen's second launch shares its geometry).
        | "ferrite_lm_head_i8p_screen"
        | "ferrite_lm_head_i8p_exact"
        | "ferrite_lm_head_i8_argmax_batched_scalar"
        | "ferrite_gdn_recurrent_exact_commit"
        | "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
        | "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
        | "ferrite_w90_gdn_spec_restore_state_fp16snap"
        // Wave 81: register-resident fused GDN prefill + GQA-8 shared-KV QSA attention
        // + Phase 2 wide-prefill T_TILE=32/64 dense/HC/MoE-builder twins.
        | "ferrite_w81_gdn_prefill_fused"
        | "ferrite_w81_gdn_wy_scan_c64"
        | "ferrite_w88_gdn_wy_scan_c64_v4"
        | "ferrite_w81_attn_qsa_exact_gqa8_i8"
        | "ferrite_w81_hc_down_inj_fp8_wmma_t32"
        | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
        | "ferrite_w81_dense_i8_proj_bf16_t64"
        | "ferrite_w81_dense_i8_proj_f32_t64"
        | "ferrite_w81_trellis_u5_wmma_t64"
        | "ferrite_w81_moe_build_groups_m16_fast"
        | "ferrite_w82_moe_build_groups_m64_fast"
        | "ferrite_w83_moe_build_groups_m128_fast"
        | "ferrite_w83_router_topk8_wmma_t16"
        | "ferrite_w83_trellis_u5_decode_i8"
        | "ferrite_w83_dense_i8_proj_bf16_t128"
        | "ferrite_w83_dense_i8_proj_f32_t128"
        | "ferrite_w83_dense_i8_rowscale_bf16_t128"
        | "ferrite_w88_dense_i8_proj_bf16_t128"
        | "ferrite_w88_dense_i8_proj_f32_t128"
        | "ferrite_w88_dense_i8_rowscale_bf16_t128"
        | "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
        | "ferrite_w83_hc_down_inj_fp8_wmma_t64"
        | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
        | "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"
        | "ferrite_w83_qsa_select_top512_local"
        | "ferrite_w83_qsa_select_top512_merge"
        | "ferrite_w84_hc_pf2_prep_fp8"
        | "ferrite_w84_hc_down_inj_pf2"
        | "ferrite_w84_hc_up_mix_pf3"
        | "ferrite_w84_hc_quant_rows_i8"
        | "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta"
        | "ferrite_w85_hc_pf2_prep_fp8"
        | "ferrite_w85_hc_down_inj_pf2_bal"
        | "ferrite_w85_hc_down_reduce"
        | "ferrite_w85_hc_up_mix_pf4_quant_i8"
        | "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta"
        | "ferrite_w87_hc_grouped_rmsnorm_scale_only"
        | "ferrite_w87_hc_down_inj_pf2_bal_nonorm"
        | "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"
        | "ferrite_w87_hc_write_bf16_slots_scale_1cta"
        | "ferrite_w87_hc_write_attn_scale_1cta"
        | "ferrite_w87_lm_head_reduce_argmax"
        | "ferrite_w88_hc_pf2_prep_fp8_norm"
        | "ferrite_w88_hc_down_inj_pf2_bal_folded"
        | "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
        | "ferrite_w88_lm_head_reduce_topk64"
        | "ferrite_w90_router_scores_e32_bf16"
        | "ferrite_w90_router_topk8_buildgrp_from_logits"
        | "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
        | "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16"
        | "ferrite_w91_shexp_gate_up_silu_wmma_t16"
        | "ferrite_w91_dense_bf16_proj_wmma_t16"
        | "ferrite_w91_router_topk8_wmma_fused_buildgrp"
        | "ferrite_w92_qsa_select_merge_top512"
        | "ferrite_w92_usel_build_g16"
        | "ferrite_w92_attn_usel_gqa8_i8"
        // Wave 97 / v0.2: shared dynamic paged QSA + batched spec PLE (256 threads).
        | "ferrite_w97_spec_restore_ple_slots"
        | "ferrite_w97_ple_conv_inject_bf16_spec_batched"
        | "ferrite_w97_attn_usel_gqa8_i8_paged" => 256,
        // Block 128: the exact TrellisU4 down + the Wave 26B grouped-M16
        // TrellisU4 pair.
        "ferrite_moe_trellis_u4_down_exact_i8"
        | "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact"
        | "ferrite_moe_trellis_u4_down_grouped_m16_exact" => 128,
        // Block 128: the Wave 50A wide-grid decoupled gate_up twins (four
        // Wave32 warps) + its fwht128 + quant epilogue (four waves, one
        // 128-column group each).
        "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32"
        | "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16"
        | "ferrite_moe_mid_fwht128_quant_i8"
        | "ferrite_w65_moe_dotrun_gate_up"
        | "ferrite_w65_moe_dotrun_down"
        | "ferrite_w75_moe_dotrun_gate_up_pf"
        | "ferrite_w75_moe_dotrun_down_pf"
        | "ferrite_w81_moe_dotrun_gu_kw1"
        | "ferrite_w81_moe_dotrun_gu_kw1_pf"
        | "ferrite_w82_moe_dotrun_gu_m64"
        | "ferrite_w82_moe_dotrun_dn_m64"
        | "ferrite_w83_moe_dotrun_gu_m128"
        | "ferrite_w83_moe_dotrun_dn_m128"
        | "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
        | "ferrite_w84_moe_dotrun_gu_m64_split_bf16"
        | "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8"
        | "ferrite_w84_moe_dotrun_dn_m128_atomic"
        | "ferrite_w84_moe_dotrun_dn_m64_atomic"
        | "ferrite_w85_moe_dotrun_dn_m128_bf16"
        | "ferrite_w85_moe_dotrun_dn_m64_bf16"
        | "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
        | "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
        | "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic"
        | "ferrite_w83_dense_bf16_proj_wmma_t32"
        | "ferrite_w83_qsa_qk_proj_bf16_wmma_t64"
        | "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
        | "ferrite_w92_pk_moe_u4_lowt"
        | "ferrite_w92_moe_dotrun_gate_up"
        | "ferrite_w92_moe_dotrun_down"
        // Wave 79C / 81 Phase 2/3: 4-wave split-KV, BF16-WMMA + coalesced-LDS HC down.
        // (`ferrite_w81_attn_qsa_pair_i8` runs 1-wave = 32 threads per CTA for full 64-CU spread.)
        | "ferrite_w79c_attn_qsa_exact_i8_splitkv4"
        // Tier 3A: the i4r split-KV twin shares the 4-wave launch contract.
        | "ferrite_w79c_attn_qsa_exact_i4r_splitkv4"
        | "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
        | "ferrite_w81_hc_down_inj_fp8_wmma_lds" => 128,
        // Block 128: the exact GDN recurrence (Wave 31A: four Wave32
        // waves x E_PER_WAVE 4 channels, grid (128/16, n_v_heads)).
        // Wave 32A: the spec companion shares the geometry. Wave 42C:
        // the manifest commit kernel IS the zero-replay gather
        // (block 256, grid (n_gdn, 1, C)); the probe-only anchor-replay
        // twins keep 128.
        "ferrite_gdn_recurrent_exact" | "ferrite_gdn_recurrent_exact_spec"
        | "ferrite_gdn_recurrent_exact_multiseq"
        // Wave 48A: the E = 32 snap7 twin keeps the 128-thread block.
        | "ferrite_gdn_recurrent_exact_spec_e32"
        // Wave 58A D3: the fused conv+recurrent spec kernel is the snap7
        // body (four Wave32 waves, E_PER_WAVE = 16) with the conv phase
        // folded in — the conv phase needs all 128 threads (one channel
        // per thread over the q/k segments + the 64-wide v half), so the
        // 32-thread default would leave 96 of 128 state channels and most
        // of s_conv unwritten (the w58a-fix regression).
        | "ferrite_w58_gdn_conv_recurrent_spec"
        | "ferrite_w81_gdn_prefill_splitv"
        | "ferrite_w81_gdn_wy_prep_c64"
        | "ferrite_w81_gdn_wy_kkt_c64"
        | "ferrite_qsa_index_bkey_update_bf16"
        | "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"
        | "ferrite_w92_qsa_score_pages_bf16_wmma_m64"
        // Wave 97 / v0.2: shared dynamic paged QSA indexer & 4-wave attention (128 threads).
        | "ferrite_w97_qsa_index_bkey_update_paged_bf16"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64"
        | "ferrite_w97_attn_qsa_splitkv4_i8_paged"
        | "ferrite_w97_attn_qsa_pair_splitkv_i8_paged"
        | "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged" => 128,
        // Block 512: the Wave 40A fused HC down+up read (grid (T, 49),
        // sixteen Wave32 warps like ferrite_hc_up_mix_quant_i8).
        "ferrite_hc_down_up_fused_fp8_i8" => 512,
        // Block 256: the Wave 32A exact-tape DFlash2 tap gather (flat copy
        // of T * hidden bf16 elements, same as the Wave 18 lean tape).
        "ferrite_dflash2_tap_gather" => 256,
        // Block 256: the Wave 30B multiseq companions (the QK-norm/KV
        // store and the PLE conv inject keep their single twins' block).
        "ferrite_qknorm_rope_kv_store_exact_i8_multiseq"
        | "ferrite_qknorm_rope_kv_store_exact_i4r_multiseq"
        | "ferrite_ple_conv_inject_bf16_multiseq" => 256,
        "ferrite_w83_attn_qsa_pair_splitkv_combine" => 64,
        "ferrite_w86_hc_enter_broadcast_bf16"
        | "ferrite_w97_attn_qsa_exact_i8_paged"
        | "ferrite_w97_attn_qsa_pair_i8_lds_paged"
        | "ferrite_w97_attn_usel_fallback_pair_i8_paged" => 32,
        // Block 32: the Wave32 pair set (conv, recurrent, gated norm,
        // attention, per-token residual writes) + the Wave 30B multiseq
        // companions (conv, attention, batched gated norm).
        _ => 32,
    }
}

/// Wave 29A: the per-sequence phases of batched decode mode. Wave 30B
/// folds each of them (plus `ExactGdnConv` and `ExactGdnNormGate`) into
/// ONE parallel `grid.z = n_seqs` multiseq launch — see
/// [`is_exact_multiseq_phase`]; this narrower predicate remains the
/// documentation anchor for the phases the Wave 29A dispatch replicated
/// serially (the GDN conv / gated-norm stages launch per token on the
/// tape; the recurrent reads its token count from the control block).
#[allow(dead_code)]
pub(crate) fn is_exact_per_seq_phase(phase: PlanPhase) -> bool {
    matches!(
        phase,
        PlanPhase::ExactGdnRecurrent
            | PlanPhase::ExactQsaQkNormRopeKv
            | PlanPhase::ExactQsaAttn
            | PlanPhase::ExactPleConvInject
    )
}

/// Wave 30B — the six exact phases that run ONE parallel `grid.z = C`
/// multiseq launch in batched decode mode (`n_seqs > 1`) instead of the
/// Wave 29A C serial launches: the four replicated per-seq phases PLUS
/// `ExactGdnConv` (the batched tape's C per-token conv steps collapse into
/// the first step's multiseq launch) and `ExactGdnNormGate` (the tape
/// routes it to the strided batched kernel at every T >= 2, so its multiseq
/// geometry is selected by the KERNEL NAME, not by `n_seqs`).
pub(crate) fn is_exact_multiseq_phase(phase: PlanPhase) -> bool {
    matches!(
        phase,
        PlanPhase::ExactGdnConv
            | PlanPhase::ExactGdnRecurrent
            | PlanPhase::ExactGdnNormGate
            | PlanPhase::ExactQsaQkNormRopeKv
            | PlanPhase::ExactQsaAttn
            | PlanPhase::ExactPleConvInject
    )
}

/// Wave 30B — the multiseq/batched companion kernel name for one exact
/// phase. The plan keeps the single-seq names (T = 1 and chain prefill
/// dispatch them untouched); the dispatch swaps in these names when
/// `batch_seqs > 1` (the five `grid.z` companions) or when the tape emits
/// `ferrite_gdn_norm_gate_had_i8_batched` (identity, already the plan name).
pub(crate) fn exact_multiseq_kernel(phase: PlanPhase, base_kernel: &str) -> Option<&'static str> {
    // Tier 3A completion: an i4r plan (step kernel carries `_i4r`) maps to
    // the i4r multiseq twins; the i8 default maps exactly as before.
    let i4r = base_kernel.contains("_i4r");
    match phase {
        PlanPhase::ExactGdnConv => Some("ferrite_gdn_conv1d_silu_exact_multiseq"),
        PlanPhase::ExactGdnRecurrent => Some("ferrite_gdn_recurrent_exact_multiseq"),
        PlanPhase::ExactGdnNormGate => Some("ferrite_gdn_norm_gate_had_i8_batched"),
        PlanPhase::ExactQsaQkNormRopeKv => Some(if i4r {
            "ferrite_qknorm_rope_kv_store_exact_i4r_multiseq"
        } else {
            "ferrite_qknorm_rope_kv_store_exact_i8_multiseq"
        }),
        PlanPhase::ExactQsaAttn => Some(if i4r {
            "ferrite_attn_qsa_exact_i4r_multiseq"
        } else {
            "ferrite_attn_qsa_exact_i8_multiseq"
        }),
        PlanPhase::ExactPleConvInject => Some("ferrite_ple_conv_inject_bf16_multiseq"),
        _ => None,
    }
}

/// Wave 30B — true when one step dispatches its multiseq/batched companion
/// (the single source of truth for the dispatch loops, the bounds audit and
/// the geometry/pack branches): batched decode (`n_seqs > 1`) swaps
/// every [`is_exact_multiseq_phase`] kernel; the batched gated-norm kernel
/// runs at EVERY T >= 2 (its tape name), including chain prefill.
pub(crate) fn exact_step_uses_multiseq(step: &KernelStep, n_seqs: usize) -> bool {
    if n_seqs > 1 && is_exact_multiseq_phase(step.phase) {
        return true;
    }
    step.kernel == "ferrite_gdn_norm_gate_had_i8_batched"
}

/// Wave 38B — the five STATEFUL phases of the multi-seq speculative verify
/// tape. With `spec` bound AND `batch_seqs > 1` the dispatch runs each of
/// them as ONE chain-geometry launch PER SEQUENCE (grid as the c=1 spec
/// tape, plane bases offset by `seq * DF_BLOCK` rows, state / KV / history
/// slot = the sequence, snapshot base = the sequence's region), reusing
/// the bit-verified c=1 spec kernels verbatim. Every other phase (the
/// row-independent HC / projections / MoE / LM head / tap gather / gated
/// norm) stays ONE batched launch over all `C * DF_BLOCK` rows.
pub(crate) fn is_exact_spec_per_seq_phase(phase: PlanPhase) -> bool {
    matches!(
        phase,
        PlanPhase::ExactGdnConv
            | PlanPhase::ExactGdnRecurrent
            | PlanPhase::ExactQsaQkNormRopeKv
            | PlanPhase::ExactQsaAttn
            | PlanPhase::ExactPleConvInject
    )
}

/// Wave 24B: per-token plane offsets (bytes) the exact packer derives
/// from the carved geometry. `token_idx` selects the row inside the
/// per-token conv / gated-norm launches (T > 1 prefill chunks).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExactOffsets {
    pub conv_ch: u64,
    pub v_dim: u64,
    pub qkv_width: u64,
    pub qsa_qg_width: u64,
    pub kv_out: u64,
    pub norm_width: u64,
    pub hidden: u64,
}

/// Derive the exact-trunk plane geometry from the config + the carved
/// GDN V-head count (the Wave 20 floor, never a hardcoded head count).
pub(crate) fn exact_offsets(cfg: &Qwen4ModelConfig, gdn_n_v_heads: u32) -> ExactOffsets {
    let n_v = gdn_n_v_heads as u64;
    let n_k = cfg.n_k_heads as u64;
    let conv_ch = (2 * n_k + n_v) * 128;
    let v_dim = n_v * 128;
    let qsa_qg_width = 2 * cfg.n_heads as u64 * cfg.head_dim as u64;
    let norm_width = (2 * cfg.hidden_size as u64).max(v_dim).max(qsa_qg_width / 2);
    // The carve takes max(gdn qkv width, qsa qg width) (carve_exact).
    let qkv_width = (conv_ch + v_dim).max(qsa_qg_width);
    ExactOffsets {
        conv_ch,
        v_dim,
        qkv_width,
        qsa_qg_width,
        kv_out: cfg.n_kv_heads as u64 * cfg.head_dim as u64,
        norm_width,
        hidden: cfg.hidden_size as u64,
    }
}

/// Wave 24B: the per-step token index for the exact tape. The conv and
/// gated-norm stages launch PER TOKEN at T > 1 (the `qkv_bf16` row pitch
/// is `conv_ch + v_dim` while the kernels read contiguous rows), so the
/// tape carries `T` steps of each and this helper maps every step to its
/// token by position: the Nth `ExactGdnConv` (or `ExactGdnNormGate`) step
/// of one layer is token N. Every other step is token 0.
pub fn exact_token_indices(plan: &DecodeGraphPlan) -> Vec<u32> {
    let mut out = vec![0u32; plan.steps.len()];
    // Keyed by (kernel name, layer): the per-token phases own exactly one
    // kernel name each, and the tape emits their steps per layer in
    // token order.
    let mut counters: HashMap<(&'static str, Option<usize>), u32> = HashMap::new();
    for step in &plan.steps {
        let per_token = matches!(
            step.phase,
            PlanPhase::ExactGdnConv | PlanPhase::ExactGdnNormGate
        );
        if per_token {
            let key = (step.kernel, step.layer);
            let n = counters.entry(key).or_insert(0);
            out[step.ordinal] = *n;
            *n += 1;
        }
    }
    out
}

/// Wave 38C: the WMMA block-geometry winner for the two affine-i8 batched
/// dense twins — 8 waves (256 threads) x 16 rows = 128 rows per block
/// (grid.x = ceil(out_dim / 128)). The w38c probe A/Bs this against the
/// 4-wave (128 threads, 64 rows) shape in ONE binary; if 4-wave wins at
/// T = 8/16/32, flip this constant AND `exact_kernel_block_threads` for
/// the two names (the kernel bodies are blockDim-generic).
const DENSE_I8_WMMA_ROWS: c_uint = 128;

/// Wave 38C: output rows per block for the affine-i8 dense phases. The EXACT
/// INT8 WMMA batched twins tile `DENSE_I8_WMMA_ROWS` rows per workgroup;
/// every other kernel of these phases (the single-token twins, the scalar
/// `_batched_scalar` A/B form) tiles 8 rows (one wave per row).
fn dense_proj_rows_per_block(kernel: &str) -> c_uint {
    match kernel {
        "ferrite_dense_i8_proj_bf16_batched"
        | "ferrite_dense_i8_proj_f32_batched"
        | "ferrite_w81_dense_i8_proj_bf16_t64"
        | "ferrite_w81_dense_i8_proj_f32_t64"
        | "ferrite_w83_dense_i8_proj_bf16_t128"
        | "ferrite_w83_dense_i8_proj_f32_t128"
        | "ferrite_w83_dense_i8_rowscale_bf16_t128"
        | "ferrite_w88_dense_i8_proj_bf16_t128"
        | "ferrite_w88_dense_i8_proj_f32_t128"
        | "ferrite_w88_dense_i8_rowscale_bf16_t128" => DENSE_I8_WMMA_ROWS,
        "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
        | "ferrite_w91_shexp_fwht_down_f32_wmma_t16" => 16,
        _ => 8,
    }
}

/// True when `kernel` is a direct `EncodingKind::AffineI8Bf16` dense projection
/// (reads `norm_i8` + `norm_scales` + `w_i8` + `w_scales_bf16`, writes BF16).
fn is_affine_i8_dense_proj_kernel(kernel: &str) -> bool {
    matches!(
        kernel,
        "ferrite_dense_i8_proj_bf16"
            | "ferrite_dense_i8_proj_bf16_batched"
            | "ferrite_dense_i8_proj_bf16_batched_scalar"
            | "ferrite_w81_dense_i8_proj_bf16_t64"
            | "ferrite_w83_dense_i8_proj_bf16_t128"
            | "ferrite_w88_dense_i8_proj_bf16_t128"
            | "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
    )
}

/// Output rows per workgroup for TrellisU5 `ssm_inz` / `attn_qg` projections.
fn trellis_u5_rows_per_block(kernel: &str) -> u64 {
    match kernel {
        "ferrite_w66_trellis_u5_wmma" => 64,
        "ferrite_dense_trellis_u5_proj_bf16_wmma"
        | "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
        | "ferrite_w66_trellis_u5_wmma_t32"
        | "ferrite_w81_trellis_u5_wmma_t64"
        | "ferrite_w83_trellis_u5_decode_i8"
        | "ferrite_w83_dense_i8_rowscale_bf16_t128"
        | "ferrite_w88_dense_i8_rowscale_bf16_t128" => 128,
        _ => 8,
    }
}

/// Wave 82: pad a guard-safe grid dimension off the 64-CU gfx1201 2048-wave
/// launch cliff (`total_waves % 2048 == 0` or `> 2016`), where extra CTAs
/// early-return immediately on their bounds check (`t0 >= t_total` etc.).
#[inline]
pub(crate) fn cliff_pad(mut dim: c_uint, other_waves: u64) -> c_uint {
    if dim == 0 || other_waves == 0 || other_waves % 2048 == 0 {
        return dim;
    }
    for _ in 0..8 {
        let rem = (dim as u64).saturating_mul(other_waves) % 2048;
        if rem != 0 && rem <= 2048 - 32 {
            return dim;
        }
        dim += 1;
    }
    dim
}

/// Wave 83: tight mathematical upper bound on the number of M=128 MoE expert
/// groups for 256 experts and `n_tokens * 8` routed slots:
/// `sum_{e=0..255} ceil(c_e / 128) <= min(slots, 256 + floor(slots / 128))`.
#[inline]
pub(crate) fn exact_moe_max_groups_m128(n_tokens: c_uint) -> c_uint {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 128);
    if mg < slots {
        while mg < slots {
            let w_dn = (mg as u64 * 32 * 4) % 2048;
            let w_gu = (mg as u64 * 8 * 4) % 2048;
            let bad_dn = w_dn == 0 || w_dn > 2048 - 32;
            let bad_gu = w_gu == 0 || w_gu > 2048 - 32;
            if !bad_dn && !bad_gu {
                break;
            }
            mg += 1;
        }
    }
    mg
}

/// Wave 82: tight mathematical upper bound on the number of M=64 MoE expert
/// groups for 256 experts and `n_tokens * 8` routed slots:
/// `sum_{e=0..255} ceil(c_e / 64) <= min(slots, 256 + floor(slots / 64))`.
/// Pads by 1-2 empty trailing groups to stay off the gfx1201 2048-wave cliff
/// for both `gu_m64` (8 * 4 = 32 waves/grp) and `dn_m64` (32 * 4 = 128 waves/grp).
#[inline]
pub(crate) fn exact_moe_max_groups_m64(n_tokens: c_uint) -> c_uint {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 64);
    if mg < slots {
        while mg < slots {
            let w_dn = (mg as u64 * 32 * 4) % 2048;
            let w_gu = (mg as u64 * 8 * 4) % 2048;
            let bad_dn = w_dn == 0 || w_dn > 2048 - 32;
            let bad_gu = w_gu == 0 || w_gu > 2048 - 32;
            if !bad_dn && !bad_gu {
                break;
            }
            mg += 1;
        }
    }
    mg
}

/// Wave 81 Phase 2: tight mathematical upper bound on the number of M=16 MoE
/// expert groups for 256 experts and `n_tokens * 8` routed slots:
/// `sum_{e=0..255} ceil(c_e / 16) <= min(slots, 256 + floor(slots / 16))`.
/// At `T <= 32` (`slots <= 256`) this equals `slots` (unchanged); at `T = 256`
/// (`slots = 2048`) it shrinks `max_groups` from `2048` to `384` (5.33x fewer
/// MoE CTAs, eliminating ~2.73M empty CTAs per 40-layer prefill chunk).
#[inline]
pub(crate) fn exact_moe_max_groups(n_tokens: c_uint) -> c_uint {
    let slots = n_tokens.saturating_mul(8);
    let mut mg = slots.min(256 + slots / 16);
    // Wave 81: avoid the 64-CU gfx1201 2048-wave launch
    // cliff (`w % 2048 == 0` or `> 2016`) for both gate_up (8/16 * 4 waves/grp)
    // and down (32 * 4 = 128 waves/grp) by padding by 1-2 empty trailing groups.
    if mg < slots {
        while mg < slots {
            let w_dn = (mg as u64 * 32 * 4) % 2048;
            let w_gu = (mg as u64 * 8 * 4) % 2048;
            let bad_dn = w_dn == 0 || w_dn > 2048 - 32;
            let bad_gu = w_gu == 0 || w_gu > 2048 - 32;
            if !bad_dn && !bad_gu {
                break;
            }
            mg += 1;
        }
    }
    mg
}

/// Wave 24B: exact launch geometry for one tape step. Grids come from the
/// parity-bin launches ([`exact_kernel_block_threads`] for the blocks);
/// the per-token conv / gated-norm stages launch one token each at any T
/// (grid x = 1; the packer offsets the plane pointers by `token_idx`).
pub(crate) fn exact_dispatch_geometry(
    step: &KernelStep,
    t_tokens: usize,
    gdn_n_v_heads: u32,
    off: &ExactOffsets,
    n_seqs: usize,
) -> ([c_uint; 3], [c_uint; 3], usize) {
    let slots = (t_tokens.max(1)) as c_uint;
    let block = exact_kernel_block_threads(step.kernel);
    // Wave 29A: in batched decode mode the per-token QSA stages launch
    // ONE sequence per launch (grid y/x = 1); every other per-seq phase
    // keeps its grid (the packer offsets the planes + state slots).
    let per_seq = n_seqs > 1;
    let grid = match step.phase {
        PlanPhase::ExactHcRead | PlanPhase::ExactHcReadFfn | PlanPhase::ExactFinalNorm => {
            match step.kernel {
                "ferrite_hc_grouped_rmsnorm_f32" => [4, slots, 1],
                // Wave 28A: one row per wave. down_inj covers lr + hc <= 8
                // rows with 33 workgroups x 8 waves (264 slots >= 260);
                // up_mix gives every 128-channel block its own workgroup
                // (hidden / 128 = 16). Wave 32B: the batched companions
                // keep the same grids; the shared is_batched_dense_kernel
                // tiling below divides grid.y by 8 (t_total clamps the
                // trailing tile).
                "ferrite_hc_down_inj_fp8" | "ferrite_hc_down_inj_fp8_batched" =>
                    [((EXACT_HC_LOW_RANK as c_uint) / 8 + 1), slots, 1],
                // Wave 51A: the WMMA twins tile 16 tokens per grid.y row
                // (down: 17 N-tiles of 16 rows; up: 16 channel blocks);
                // the shared tiling below divides grid.y by 16.
                "ferrite_hc_down_inj_fp8_wmma" | "ferrite_w81_hc_down_inj_fp8_wmma_t32" => [17, slots, 1],
                "ferrite_w81_hc_down_inj_fp8_wmma_lds" | "ferrite_w83_hc_down_inj_fp8_wmma_t64" => {
                    [5, slots, 1]
                }
                "ferrite_hc_up_mix_quant_i8" | "ferrite_hc_up_mix_quant_i8_batched" => [16, slots, 1],
                "ferrite_hc_up_mix_quant_i8_wmma"
                | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
                | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64" => [16, slots, 1],
                // Wave 56A leg H: the fused HC read — 17 down blocks +
                // 16 up blocks in ONE launch (the shared tiling divides
                // grid.y by 16, M_TILE = 16).
                "ferrite_w56_hc_read_fused" => [33, slots, 1],
                // Wave 40A: the fused down + up pair — one workgroup row
                // per token, 49 column groups (33 down + 16 up).
                "ferrite_hc_down_up_fused_fp8_i8" => [slots, 49, 1],
                // Wave 84: PF2/PF3 HC prefill pipeline.
                "ferrite_w84_hc_pf2_prep_fp8" => [256, 1, 1],
                "ferrite_w84_hc_down_inj_pf2" => [(EXACT_HC_LOW_RANK as c_uint) / 64, slots, 1],
                "ferrite_w84_hc_up_mix_pf3" => [(off.hidden / 16) as c_uint, slots, 1],
                "ferrite_w84_hc_quant_rows_i8" => [slots, 1, 1],
                // Wave 85: Balanced PF2 down + K-split reduce + PF4 fused up_mix/FWHT/i8.
                "ferrite_w85_hc_pf2_prep_fp8" => [256, 1, 1],
                "ferrite_w85_hc_down_inj_pf2_bal" => [slots.div_ceil(64), hc_pf2_ks(t_tokens), 1],
                "ferrite_w85_hc_down_reduce" => [slots, 1, 1],
                "ferrite_w85_hc_up_mix_pf4_quant_i8" => [(off.hidden / 128) as c_uint, slots, 1],
                // Wave 87: OutNorm elimination.
                "ferrite_w87_hc_grouped_rmsnorm_scale_only" => [slots, 1, 1],
                "ferrite_w87_hc_down_inj_pf2_bal_nonorm" => [slots.div_ceil(64), hc_pf2_ks(t_tokens), 1],
                "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm" => [(off.hidden / 128) as c_uint, slots, 1],
                // Wave 88: Folded-norm prep + epilogue-scaled PF2 down (k_splits=4 always).
                "ferrite_w88_hc_pf2_prep_fp8_norm" => [256, 1, 1],
                "ferrite_w88_hc_down_inj_pf2_bal_folded" => [slots.div_ceil(64), 4, 1],
                _ => [1, 1, 1],
            }
        }
        // Wave 29A: the fused hc-write + grouped-RMSNorm twins (the exact
        // ferrite_hc_grouped_rmsnorm_f32 geometry: one (branch, token)
        // workgroup pair). Wave 71A / 74A: the 3-phase fused write+norm+read
        // twins use grid (32, ceil(T/16)) for T <= 8 and (64, ceil(T/16)) for T > 8.
        PlanPhase::ExactHcWriteAndGroupedRmsnorm
        | PlanPhase::ExactHcWriteF32AndGroupedRmsnorm => {
            if matches!(
                step.kernel,
                "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
                    | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
            ) {
                [64, slots, 1]
            } else if matches!(
                step.kernel,
                "ferrite_w71_hc_write_bf16_norm_read_fused"
                    | "ferrite_w71_hc_write_f32_norm_read_fused"
                    | "ferrite_w75_hc_write_bf16_norm_read_fused_pf"
                    | "ferrite_w75_hc_write_f32_norm_read_fused_pf"
            ) {
                let gx = if slots > 8 { 64 } else { 32 };
                [gx, slots, 1]
            } else if step.kernel == "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"
                || step.kernel == "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta"
                || step.kernel == "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta"
                || step.kernel == "ferrite_w87_hc_write_bf16_slots_scale_1cta"
                || step.kernel == "ferrite_w87_hc_write_attn_scale_1cta"
                || step.kernel == "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
            {
                [slots, 1, 1]
            } else {
                [4, slots, 1]
            }
        }
        // Wave 37A / 67A: `ferrite_w66_trellis_u5_wmma` tiles 64 output rows per
        // workgroup, the legacy/t32 WMMA twins tile 128, and the scalar
        // twins tile 8.
        PlanPhase::ExactGdnInProj => {
            if step.kernel == "ferrite_w83_trellis_u5_decode_i8" {
                [(off.qkv_width / 128) as c_uint, (off.hidden / 128) as c_uint, 1]
            } else if is_affine_i8_dense_proj_kernel(step.kernel) {
                let d = dense_proj_rows_per_block(step.kernel) as u64;
                [((off.qkv_width + d - 1) / d) as c_uint, slots, 1]
            } else {
                let per_blk = trellis_u5_rows_per_block(step.kernel);
                [(off.qkv_width / per_blk) as c_uint, slots, 1]
            }
        }
        PlanPhase::ExactGdnAbProj => {
            if step.kernel == "ferrite_w83_dense_bf16_proj_wmma_t32"
                || step.kernel == "ferrite_w91_dense_bf16_proj_wmma_t16"
            {
                [(2 * gdn_n_v_heads).div_ceil(16).max(1), slots, 1]
            } else {
                [(2 * gdn_n_v_heads / 8).max(1) as c_uint, slots, 1]
            }
        }
        // Wave 30B: the multiseq companions run grid.z = n_seqs (ONE
        // parallel launch replaces the C serial per-seq launches); the
        // single-seq grids stay untouched at n_seqs == 1.
        PlanPhase::ExactGdnConv => {
            if step.kernel == "ferrite_w81_gdn_wy_prep_c64" {
                let gx = (off.conv_ch / 128) as c_uint;
                let gy = cliff_pad(slots.div_ceil(64), gx as u64 * 4);
                [gx, gy, 1]
            } else if per_seq {
                [(off.conv_ch / 32) as c_uint, 1, n_seqs as c_uint]
            } else {
                [(off.conv_ch / 32) as c_uint, 1, 1]
            }
        }
        // Wave 31A: block 128 = four waves, each walking E_PER_WAVE value
        // channels. Wave 34A: E_PER_WAVE = 8 -> grid.x = 128 / (4 * 8) = 4
        // (each wave streams 8 state rows: 8 independent float4 loads in
        // flight, half the per-block gate/qk-norm prologue).
        // Wave 30B: grid.z = n_seqs.
        PlanPhase::ExactGdnRecurrent => {
            if step.kernel == "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
                || step.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
            {
                // Wave 71B / 90A: fused conv + recurrent + gated RMSNorm + FWHT-128 +
                // quant_i8 spec kernel (`grid = (n_v_heads, 1, C)`, block 256).
                [gdn_n_v_heads, 1, n_seqs.max(1) as c_uint]
            } else if step.kernel == "ferrite_w81_gdn_prefill_fused" {
                // Wave 81: register-resident fused GDN prefill kernel (`grid = (n_v_heads, 1, 1)`).
                [gdn_n_v_heads, 1, 1]
            } else if step.kernel == "ferrite_w81_gdn_prefill_splitv" {
                // Wave 81 Phase 2: 128-CTA split-V-row GDN prefill across all 64 CUs.
                [4, gdn_n_v_heads, 1]
            } else if step.kernel == "ferrite_w81_gdn_wy_kkt_c64" {
                // Wave 81 Phase 3: C=64 chunked WY K@K^T + 64x64 inverse (`grid = (ceil(T/64), n_k_heads, 1)`).
                let n_k = ((off.conv_ch / 128).saturating_sub(gdn_n_v_heads as u64) / 2).max(1) as c_uint;
                let gx = cliff_pad(slots.div_ceil(64), n_k as u64 * 4);
                [gx, n_k, 1]
            } else if step.kernel == "ferrite_w81_gdn_wy_scan_c64" {
                // Wave 81 Phase 3: C=64 chunked WY scan + state update (`grid = (2, n_v_heads, 1)`).
                [2, gdn_n_v_heads, 1]
            } else if step.kernel == "ferrite_w88_gdn_wy_scan_c64_v4" {
                // Wave 88: 4-CTA split-V C=64 chunked WY scan (`grid = (4, n_v_heads, 1)`).
                [4, gdn_n_v_heads, 1]
            } else if per_seq {
                // Wave 45A: the batched multiseq kernel re-bodies at
                // E_PER_WAVE = 32 -> grid.x = 128 / (4 * 32) = 1 (the
                // w45a_probe leg M measured 0.78x at C = 16 with 0 byte
                // diffs; Wave 44A had E = 16 / grid.x = 2 at 0.62x).
                [1, gdn_n_v_heads, n_seqs as c_uint]
            } else if step.kernel == "ferrite_gdn_recurrent_exact_spec"
                || step.kernel == "ferrite_w58_gdn_conv_recurrent_spec"
            {
                // Wave 45A: the snap7 spec kernel re-bodies at
                // E_PER_WAVE = 16 -> grid.x = 128 / (4 * 16) = 2 (the
                // w45a_probe leg S measured 0.98x at C = 1 and 0.40x at
                // C = 4 with 0 byte diffs). The chain keeps E = 8 /
                // grid.x = 4: the leg C E = 16 twin lost (1.02x / 1.01x).
                // Wave 58A D3: the fused conv+recurrent kernel carries the
                // same E = 16 geometry (grid (2, n_v, C)).
                [2, gdn_n_v_heads, 1]
            } else if step.kernel == "ferrite_gdn_recurrent_exact_spec_e32" {
                // Wave 48A: the E = 32 snap7 twin -> grid.x = 128 / (4 * 32)
                // = 1; the multi-seq spec verify dispatch swaps to it (the
                // w48a_probe leg G measured 0.378x at C = 4 with 0 diffs).
                [1, gdn_n_v_heads, 1]
            } else {
                [4, gdn_n_v_heads, 1]
            }
        }
        // Wave 30B: the tape routes the batched gated-norm kernel by NAME
        // (every T >= 2, chain prefill and batched decode alike): grid
        // (n_v_heads, T, 1), one workgroup row per token/sequence. T = 1
        // keeps the per-token single kernel at (1, n_v_heads).
        PlanPhase::ExactGdnNormGate => {
            if step.kernel == "ferrite_gdn_norm_gate_had_i8_batched" {
                [gdn_n_v_heads, slots, 1]
            } else {
                [1, gdn_n_v_heads, 1]
            }
        }
        PlanPhase::ExactGdnOutProj | PlanPhase::ExactQsaOutProj => {
            // Wave 38C: the affine-i8 batched twins tile DENSE_I8_WMMA_ROWS
            // rows per workgroup; every other kernel of the phase tiles 8.
            let d = dense_proj_rows_per_block(step.kernel) as u64;
            [((off.hidden + d - 1) / d) as c_uint, slots, 1]
        }
        PlanPhase::ExactQsaQgProj => {
            if step.kernel == "ferrite_w83_trellis_u5_decode_i8" {
                [(off.qsa_qg_width / 128) as c_uint, (off.hidden / 128) as c_uint, 1]
            } else if is_affine_i8_dense_proj_kernel(step.kernel) {
                let d = dense_proj_rows_per_block(step.kernel) as u64;
                [((off.qsa_qg_width + d - 1) / d) as c_uint, slots, 1]
            } else {
                let per_blk = trellis_u5_rows_per_block(step.kernel);
                [(off.qsa_qg_width / per_blk) as c_uint, slots, 1]
            }
        }
        PlanPhase::ExactQsaKProj | PlanPhase::ExactQsaVProj => {
            if step.kernel == "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16" {
                [off.kv_out.div_ceil(16) as c_uint, 2, slots.div_ceil(16)]
            } else {
                let d = dense_proj_rows_per_block(step.kernel) as u64;
                [((off.kv_out + d - 1) / d) as c_uint, slots, 1]
            }
        }
        PlanPhase::ExactQsaQkNormRopeKv => {
            if per_seq
                && (step.kernel == "ferrite_qknorm_rope_kv_store_exact_i8_multiseq"
                    || step.kernel == "ferrite_qknorm_rope_kv_store_exact_i4r_multiseq")
            {
                [1, QSA_NORM_TASKS as c_uint, n_seqs as c_uint]
            } else {
                [slots, QSA_NORM_TASKS as c_uint, 1]
            }
        }
        PlanPhase::ExactQsaKvOnlyNormStore => [slots, QSA_NORM_KV_HEADS as c_uint, 1],
        PlanPhase::ExactQsaIdxKeyOnly => {
            if step.kernel == "ferrite_w97_qsa_index_bkey_update_paged_bf16" {
                let c = n_seqs.max(1);
                let tok_per_seq = (t_tokens / c).max(1);
                let gx = if c == 1 && tok_per_seq >= 16 {
                    cliff_pad((tok_per_seq as c_uint).div_ceil(4) + 1, 4)
                } else {
                    1
                };
                [gx, c as c_uint, 1]
            } else {
                let gx = if t_tokens >= 16 {
                    cliff_pad(slots.div_ceil(4) + 1, 4)
                } else {
                    1
                };
                [gx, 1, 1]
            }
        }
        PlanPhase::ExactQsaAttn => {
            if per_seq
                && (step.kernel == "ferrite_attn_qsa_exact_i8_multiseq"
                    || step.kernel == "ferrite_attn_qsa_exact_i4r_multiseq")
            {
                [16, 1, n_seqs as c_uint]
            } else if matches!(
                step.kernel,
                "ferrite_w81_attn_qsa_pair_i8"
                    | "ferrite_w88_attn_qsa_pair_i8_lds"
                    | "ferrite_w97_attn_qsa_pair_i8_lds_paged"
            ) {
                [2, cliff_pad(slots.div_ceil(2), 2), 1]
            } else if matches!(
                step.kernel,
                "ferrite_w81_attn_qsa_exact_gqa8_i8"
                    | "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
                    | "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged"
            ) {
                [2, slots, 1]
            } else {
                [16, slots, 1]
            }
        }
        PlanPhase::ExactHcWriteResidual | PlanPhase::ExactHcWriteFfn => {
            if step.kernel == "ferrite_w85_hc_write_residual_bf16_slots" {
                [(off.hidden / 256) as c_uint, slots, 1]
            } else {
                [(off.hidden / 128) as c_uint, slots, 1]
            }
        }
        PlanPhase::ExactRouter => {
            if step.kernel == "ferrite_w83_router_topk8_wmma_t16" {
                [cliff_pad(slots.div_ceil(16), 8), 1, 1]
            } else if step.kernel == "ferrite_w90_router_scores_e32_bf16" {
                [(crate::scheduler::MOE_N_EXPERTS as c_uint).div_ceil(32), slots, 1]
            } else if step.kernel == "ferrite_w90_router_topk8_buildgrp_from_logits" {
                [1, 1, 1]
            } else if step.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp" {
                [32, 1, 1]
            } else {
                [slots, 1, 1]
            }
        }
        // Wave 29A: the on-GPU MoE group builder is ONE workgroup (256
        // threads = one per expert); the fixed grid.y = max_groups launch
        // of the grouped pair carries trailing count=0 groups.
        PlanPhase::ExactMoeBuildGroups => [1, 1, 1],
        // Wave 25B: one 256-thread workgroup per 128-column FWHT/scale
        // group: [inter_dim / 128, slots * 8, 1] (the group's amax and
        // recorded scale must live in ONE workgroup). The grouped-M16 pair
        // uses the same grid with `max_groups = T * 8` groups.
        PlanPhase::ExactMoeGateUp => {
            let max_g = exact_moe_max_groups(slots);
            if matches!(
                step.kernel,
                "ferrite_pk_moe_u4_t8" | "ferrite_pk_moe_u4_t8_pf" | "ferrite_w92_pk_moe_u4_lowt"
            ) {
                // Wave 75D / 92: 56 persistent CTAs (1 CTA/CU on 56 of 64 R9700 CUs,
                // leaving 8 CUs headroom for the shared-expert aux stream).
                [56, 1, 1]
            } else if step.kernel == "ferrite_w83_moe_dotrun_gu_m128" {
                [(MOE_INTER_DIM_EXACT / 64) as c_uint, exact_moe_max_groups_m128(slots), 1]
            } else if step.kernel == "ferrite_w82_moe_dotrun_gu_m64" {
                // Wave 82: M=64 (NT=4 x 16-row) KW=1, RTB=4 wide-prefill gate_up.
                [(MOE_INTER_DIM_EXACT / 64) as c_uint, exact_moe_max_groups_m64(slots), 1]
            } else if step.kernel == "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
                || step.kernel == "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
            {
                [2 * MOE_INTER_DIM_EXACT.div_ceil(64), exact_moe_max_groups_m128(slots), 1]
            } else if step.kernel == "ferrite_w84_moe_dotrun_gu_m64_split_bf16" {
                [2 * MOE_INTER_DIM_EXACT.div_ceil(64), exact_moe_max_groups_m64(slots), 1]
            } else if step.kernel == "ferrite_w81_moe_dotrun_gu_kw1"
                || step.kernel == "ferrite_w81_moe_dotrun_gu_kw1_pf"
            {
                // Wave 81 Phase 2: KW=1, RTB=4 wide-prefill gate_up tiles 64 cols/block.
                [(MOE_INTER_DIM_EXACT / 64) as c_uint, max_g, 1]
            } else if step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32"
                || step.kernel == "ferrite_w65_moe_dotrun_gate_up"
                || step.kernel == "ferrite_w75_moe_dotrun_gate_up_pf"
                || step.kernel == "ferrite_w92_moe_dotrun_gate_up"
            {
                // Wave 50A / 65B / 81P2 / 92: wide-grid decoupled twins tile 32
                // columns across tight `exact_moe_max_groups(slots)` groups.
                [(MOE_INTER_DIM_EXACT / 32) as c_uint, max_g, 1]
            } else if step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16" {
                [(MOE_INTER_DIM_EXACT / 16) as c_uint, max_g, 1]
            } else if step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact"
                || step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w"
            {
                [MOE_INTER_DIM_EXACT / 128, max_g, 1]
            } else {
                [MOE_INTER_DIM_EXACT / 128, slots * 8, 1]
            }
        }
        PlanPhase::ExactMoeGateUpFwq => [slots * 8, 1, 1],
        PlanPhase::ExactMoeDown => {
            let gy = if step.kernel == "ferrite_w83_moe_dotrun_dn_m128"
                || step.kernel == "ferrite_w84_moe_dotrun_dn_m128_atomic"
                || step.kernel == "ferrite_w85_moe_dotrun_dn_m128_bf16"
                || step.kernel == "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
                || step.kernel == "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic"
            {
                exact_moe_max_groups_m128(slots)
            } else if step.kernel == "ferrite_w82_moe_dotrun_dn_m64"
                || step.kernel == "ferrite_w84_moe_dotrun_dn_m64_atomic"
                || step.kernel == "ferrite_w85_moe_dotrun_dn_m64_bf16"
            {
                exact_moe_max_groups_m64(slots)
            } else if matches!(
                step.kernel,
                "ferrite_moe_trellis_u4_down_grouped_m16_exact"
                    | "ferrite_w65_moe_dotrun_down"
                    | "ferrite_w75_moe_dotrun_down_pf"
                    | "ferrite_w92_moe_dotrun_down"
            ) {
                exact_moe_max_groups(slots)
            } else {
                slots * 8
            };
            [(off.hidden.div_ceil(64)) as c_uint, gy, 1]
        }
        PlanPhase::ExactShexpGate => [slots, 1, 1],
        PlanPhase::ExactShexpGateUp => {
            if step.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16" {
                [MOE_INTER_DIM_EXACT.div_ceil(8), slots, 1]
            } else {
                [4, slots, 1]
            }
        }
        PlanPhase::ExactShexpDown => {
            let d = dense_proj_rows_per_block(step.kernel) as u64;
            [((off.hidden + d - 1) / d) as c_uint, slots, 1]
        }
        // Wave 39C: the EXACT INT8 WMMA batched LM head tiles 128 vocab
        // rows per 8-wave block (grid x = ceil(vocab / 128)); the scalar
        // singles keep the 32-row-chunk grid. Wave 55A: the dual-M-tile
        // twin shares the 128-row grid (grid.y = ceil(T / 32) via the
        // tiling below).
        PlanPhase::ExactLmHead
            if matches!(
                step.kernel,
                "ferrite_lm_head_i8_argmax_batched" | "ferrite_lm_head_i8_argmax_batched_t32"
            ) =>
        {
            [LM_HEAD_N_CHUNKS_128 as c_uint, slots, 1]
        }
        // Wave 39C: the scalar sudot4 batched twin (T_TILE = 8, 32-row
        // chunks) — routed for T <= 16 where the adjacent A/B (w39c_probe
        // leg 2) measured it 2.0x faster than the WMMA kernel at T = 4/8
        // and equal at T = 16 (the WMMA tile wastes half its token columns
        // below T = 16); the WMMA kernel keeps T > 16 (1.16x at T = 32).
        PlanPhase::ExactLmHead if step.kernel == "ferrite_lm_head_i8_argmax_batched_scalar" => {
            [LM_HEAD_N_CHUNKS as c_uint, slots, 1]
        }
        PlanPhase::ExactLmHead => [LM_HEAD_N_CHUNKS as c_uint, slots, 1],
        // -- Wave 27A: the GPU PLE seam grids (the ferrite_ple_gpu_parity
        // launches pin every one). --
        // One 512-thread block (16 waves) per token row.
        PlanPhase::ExactPleQuant => [slots, 1, 1],
        // ple_key [8192, 2048] / ple_value [2048, 2048]: ceil(out / rows)
        // row blocks per token (Wave 38C: the affine-i8 batched twins tile
        // DENSE_I8_WMMA_ROWS rows; every other kernel tiles 8).
        PlanPhase::ExactPleKeyProj => {
            let d = dense_proj_rows_per_block(step.kernel) as u64;
            [((PLE_HN as u64 + d - 1) / d) as c_uint, slots, 1]
        }
        PlanPhase::ExactPleValueProj => {
            let d = dense_proj_rows_per_block(step.kernel) as u64;
            [((PLE_N_EMBD as u64 + d - 1) / d) as c_uint, slots, 1]
        }
        // One (t, hyper-connection stream) block per token: (T, 4).
        PlanPhase::ExactPleGate => [slots, (PLE_HN as u64 / PLE_N_EMBD as u64) as c_uint, 1],
        // 8192 channels / 256 threads: (1, 32); all T walk inside
        // (chain mode), ONE sequence per launch z = 1 (Wave 29A
        // replication) or grid.z = n_seqs (Wave 30B multiseq).
        PlanPhase::ExactPleConvInject => {
            if per_seq || step.kernel == "ferrite_w97_ple_conv_inject_bf16_spec_batched" {
                [1, (PLE_HN as u64 / 256) as c_uint, n_seqs.max(1) as c_uint]
            } else {
                [1, (PLE_HN as u64 / 256) as c_uint, 1]
            }
        }
        // Wave 32A: DFlash2 tap gather on the exact spec tape — flat copy
        // of T * hidden bf16 elements, 256 threads per block.
        PlanPhase::DflashTapGather => {
            [((slots as u64 * off.hidden) / 256).max(1) as c_uint, 1, 1]
        }
        other => panic!("exact tape: unexpected phase {other:?}"),
    };
    // Wave 30A: the batched dense companions tile tokens 8-per-workgroup-row
    // (`grid.y = ceil(T / 8)`; the kernel clamps its tile with
    // `t_cnt = min(8, t_total - blockIdx.y * 8)`). Every other exact kernel
    // keeps the per-token `grid.y = T`. Wave 34A: the TT = 16 trellis twin
    // tiles 16 per row (`grid.y = ceil(T / 16)`). Wave 38C: the two affine-i8
    // WMMA batched twins tile 16 per row (T_TILE = 16).
    let grid = if is_batched_dense_kernel(step.kernel) {
        // Wave 39C: the scalar lm_head batched twin (T_TILE = 8, routed
        // for T <= 16) tiles 8 tokens per grid.y row like the Wave 30A
        // scalar companion; the WMMA kernel tiles 16. Wave 43A: the
        // up-mix companion tiles 4 (T_TILE = 4) and the shexp gate_up
        // companion tiles 16 (EXACT INT8 WMMA, T_TILE = 16).
        let tile = if step.kernel == "ferrite_hc_up_mix_quant_i8_batched" {
            4
        } else if step.kernel == "ferrite_w83_dense_i8_proj_bf16_t128"
            || step.kernel == "ferrite_w83_dense_i8_proj_f32_t128"
            || step.kernel == "ferrite_w83_dense_i8_rowscale_bf16_t128"
            || step.kernel == "ferrite_w84_hc_up_mix_pf3"
        {
            128
        } else if step.kernel == "ferrite_w81_dense_i8_proj_bf16_t64"
            || step.kernel == "ferrite_w81_dense_i8_proj_f32_t64"
            || step.kernel == "ferrite_w88_dense_i8_proj_bf16_t128"
            || step.kernel == "ferrite_w88_dense_i8_proj_f32_t128"
            || step.kernel == "ferrite_w88_dense_i8_rowscale_bf16_t128"
            || step.kernel == "ferrite_w81_trellis_u5_wmma_t64"
            || step.kernel == "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
            || step.kernel == "ferrite_w83_hc_down_inj_fp8_wmma_t64"
            || step.kernel == "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
            || step.kernel == "ferrite_w84_hc_down_inj_pf2"
        {
            // Wave 81P2 / 83 / 88: T_TILE = 64 wide-prefill WMMA twins.
            64
        } else if step.kernel == "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
            || step.kernel == "ferrite_w66_trellis_u5_wmma_t32"
            || step.kernel == "ferrite_lm_head_i8_argmax_batched_t32"
            || step.kernel == "ferrite_w81_hc_down_inj_fp8_wmma_t32"
            || step.kernel == "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
            || step.kernel == "ferrite_w83_dense_bf16_proj_wmma_t32"
            || step.kernel == "ferrite_w85_hc_up_mix_pf4_quant_i8"
            || step.kernel == "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"
        {
            // Wave 55A / 67A / 81 Phase 2: T_TILE = 32 dual-M-tile twins.
            32
        } else if step.kernel == "ferrite_hc_down_inj_fp8_wmma"
            || step.kernel == "ferrite_w81_hc_down_inj_fp8_wmma_lds"
            || step.kernel == "ferrite_hc_up_mix_quant_i8_wmma"
            || step.kernel == "ferrite_w56_hc_read_fused"
            || step.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"
            || step.kernel == "ferrite_w71_hc_write_f32_norm_read_fused"
            || step.kernel == "ferrite_w75_hc_write_bf16_norm_read_fused_pf"
            || step.kernel == "ferrite_w75_hc_write_f32_norm_read_fused_pf"
            || step.kernel == "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
            || step.kernel == "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
            || step.kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
            || step.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16"
            || step.kernel == "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
            || step.kernel == "ferrite_w91_dense_bf16_proj_wmma_t16"
            || step.kernel == "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
            || step.kernel == "ferrite_dense_trellis_u5_proj_bf16_wmma"
            || step.kernel == "ferrite_w66_trellis_u5_wmma"
            || step.kernel == "ferrite_dense_i8_proj_bf16_batched"
            || step.kernel == "ferrite_dense_i8_proj_f32_batched"
            || step.kernel == "ferrite_lm_head_i8_argmax_batched"
            || step.kernel == "ferrite_shexp_i8_gate_up_silu_had_batched"
            // Wave 52A D3: the fused twin shares the WMMA body's T_TILE.
            || step.kernel == "ferrite_shexp_i8_gate_up_silu_had_fused"
        {
            16
        } else {
            8
        };
        let mut gy = grid[1].div_ceil(tile);
        if matches!(
            step.kernel,
            "ferrite_w81_trellis_u5_wmma_t64"
                | "ferrite_w81_dense_i8_proj_bf16_t64"
                | "ferrite_w81_dense_i8_proj_f32_t64"
                | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
                | "ferrite_shexp_i8_gate_up_silu_had_batched"
                | "ferrite_w83_dense_i8_proj_bf16_t128"
                | "ferrite_w83_dense_i8_proj_f32_t128"
                | "ferrite_w83_dense_i8_rowscale_bf16_t128"
                | "ferrite_w88_dense_i8_proj_bf16_t128"
                | "ferrite_w88_dense_i8_proj_f32_t128"
                | "ferrite_w88_dense_i8_rowscale_bf16_t128"
                | "ferrite_w83_dense_bf16_proj_wmma_t32"
                | "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
                | "ferrite_w83_hc_down_inj_fp8_wmma_t64"
                | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
        ) {
            // Wave 81P3 / 82: avoid the 64-CU gfx1201 2048-wave launch cliff
            // across all guard-safe wide-prefill kernels (extra y-tiles
            // early-return immediately on `t0 >= t_total`).
            gy = cliff_pad(gy, (grid[0] as u64) * ((block / 32) as u64));
        }
        [grid[0], gy, grid[2]]
    } else {
        grid
    };
    (grid, [block, 1, 1], 0)
}

/// Pack the exact argument list of one kernel, in `.hip` signature order.
/// Returns the argument count (the audit asserts it equals the parsed
/// `.hip` parameter count). Per-token launches offset their plane
/// pointers by `token_idx` (the `ExactOffsets` geometry); the control
/// block, the MoE `colf = nullptr` fold and the shared-expert gate
/// scalar follow the parity-bin contracts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_exact_args(
    args: &mut KernelArgs,
    step: &KernelStep,
    ctx: &ExactStepCtx<'_>,
    scratch: &ExactScratchLayout,
    bindings: &ModelWeightBindings,
    off: &ExactOffsets,
    token_idx: u32,
) -> usize {
    let _ = token_idx; // set per branch below (the linters see one use)
    let layer = step.layer.and_then(|l| bindings.layers.get(l).copied());
    let t = ctx.batch_t.max(1);
    let t64 = t as u64;
    let tok = token_idx as u64;
    let p = |s: &VramSlice| ctx.arena_base + s.byte_offset as u64;
    let n_v = ctx.gdn_n_v_heads;
    let n_kv = ctx.cfg.n_kv_heads;
    let head_dim = ctx.cfg.head_dim;
    let hc = ctx.cfg.hc_count;
    let hidden = ctx.cfg.hidden_size as u64;
    let lr = EXACT_HC_LOW_RANK as u32;
    let hn = (hc as u64 * hidden) as u32;
    let n_hid = ctx.cfg.hidden_size as u32;
    // Per-token plane offsets (bytes).
    let qkv_row = off.qkv_width * 2;
    let conv_row = off.conv_ch * 2;
    let y_row = off.v_dim * 2;
    let norm_row = off.norm_width;
    let scale_row = (off.norm_width / 128) * 4;
    // Wave 29A: batched-decode per-seq geometry. `seq` is the CURRENT
    // replicated launch's sequence index (ctx.n_seqs == 1 -> 0 for every
    // launch and every offset below collapses to the chain-mode base).
    let seq = ctx.seq as u64;
    // Wave 29A fix (w29a-batch-stride): the persistent state slots live
    // in the CARVE geometry — `scratch.n_seqs` slots per layer, fixed at
    // startup — while `ctx.n_seqs` is the runtime mode width (1 during a
    // chain prefill, C during batched decode). Chain prefill and batched
    // decode must land on the SAME (layer, seq) slot, so every state
    // stride below uses carved_ns; ctx.n_seqs only selects the slot INDEX
    // (state_seq / tok above).
    let carved_ns = scratch.n_seqs.max(1) as u64;
    // Wave 29A: the recurrent's STATE slot follows `state_seq` — the
    // replicated launch's sequence in batched decode, or the backend's
    // `seq_slot` for a chain-mode prefill leg (one chain prefill per
    // sequence writes its own state slot). The row planes stay at the
    // chain base (the chunk's rows).
    let state_seq = if ctx.n_seqs > 1 { seq } else { ctx.state_seq as u64 };
    let kv_row = off.kv_out * 2;
    let qg_row = off.qsa_qg_width * 2;
    let qn_row = (ctx.cfg.n_heads as u64) * (ctx.cfg.head_dim as u64) * 2;
    let sel_stride = (EXACT_QSA_SELECTED_STRIDE as u64) * 4;
    let hist_stride = 3 * conv_row;
    let state_stride = n_v as u64 * 128 * 128 * 4;
    let _ = (t64, p);
    match step.phase {
        PlanPhase::ExactHcRead | PlanPhase::ExactHcReadFfn | PlanPhase::ExactFinalNorm => {
            let (norm_w, w_down, w_inj, w_up) = match (step.phase, &layer) {
                (_, Some(l)) if step.phase == PlanPhase::ExactHcRead => (
                    l.hc.attn_hc_norm,
                    l.hc.attn_hc_down,
                    l.hc.attn_hc_inject,
                    l.hc.attn_hc_up,
                ),
                (_, Some(l)) => (
                    l.hc.ffn_hc_norm,
                    l.hc.ffn_hc_down,
                    l.hc.ffn_hc_inject,
                    l.hc.ffn_hc_up,
                ),
                _ => (
                    bindings.output_hc_norm,
                    bindings.output_hc_down,
                    0u64, // w_inj = nullptr: the final collapse has no inject
                    bindings.output_hc_up,
                ),
            };
            match step.kernel {
                "ferrite_hc_grouped_rmsnorm_f32" => {
                    args.push(p(&scratch.hc_stream));
                    args.push(norm_w);
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(EXACT_EPS);
                    args.push(EXACT_WADD);
                    args.push(n_hid);
                    args.push(hn);
                }
                "ferrite_hc_down_inj_fp8"
                | "ferrite_hc_down_inj_fp8_batched"
                | "ferrite_hc_down_inj_fp8_wmma"
                | "ferrite_w81_hc_down_inj_fp8_wmma_t32"
                | "ferrite_w81_hc_down_inj_fp8_wmma_lds"
                | "ferrite_w83_hc_down_inj_fp8_wmma_t64" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_inj);
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(EXACT_INV_HC);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                }
                "ferrite_hc_up_mix_quant_i8"
                | "ferrite_hc_up_mix_quant_i8_batched"
                | "ferrite_hc_up_mix_quant_i8_wmma"
                | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
                | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(p(&scratch.hc_z_f32));
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(EXACT_INV_HC);
                    args.push(n_hid);
                    args.push(hn);
                    args.push(lr);
                }
                // Wave 56A leg H: the fused HC read — the down args, then
                // the up args, then the barrier plane; the A half (blocks
                // 0..16) writes z/inj and the B half (blocks 17..32) reads
                // them past the arrive counter. The trailing t_total is
                // the shared tail.
                "ferrite_w56_hc_read_fused" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_inj);
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(p(&scratch.hc_barrier));
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(EXACT_INV_HC);
                    args.push(n_hid);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                }
                // Wave 40A: the fused down + up pair (grid (T, 49),
                // block 512) — the down args first, then the up args; the
                // kernel re-derives z in its own up-block waves.
                "ferrite_hc_down_up_fused_fp8_i8" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_inj);
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(EXACT_INV_HC);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                    args.push(n_hid);
                }
                // Wave 84: PF2/PF3 4-kernel HC prefill pipeline.
                "ferrite_w84_hc_pf2_prep_fp8" => {
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    args.push(hn);
                    args.push(lr);
                }
                "ferrite_w84_hc_down_inj_pf2" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(w_inj);
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(EXACT_INV_HC);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                }
                "ferrite_w84_hc_up_mix_pf3" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(p(&scratch.hc_z_f32));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(EXACT_INV_HC);
                    args.push(n_hid);
                    args.push(hn);
                    args.push(lr);
                }
                "ferrite_w84_hc_quant_rows_i8" => {
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(n_hid);
                    args.push(t as u32);
                }
                // Wave 85: Balanced PF2 down + K-split reduce + PF4 fused up_mix/FWHT/i8.
                "ferrite_w85_hc_pf2_prep_fp8" => {
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    args.push(hn);
                    args.push(lr);
                }
                "ferrite_w85_hc_down_inj_pf2_bal" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(w_inj);
                    args.push(p(&scratch.hc_pf2_part_f32));
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(EXACT_INV_HC);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                    args.push(t as u32);
                    args.push(hc_pf2_ks(t));
                }
                "ferrite_w85_hc_down_reduce" => {
                    args.push(p(&scratch.hc_pf2_part_f32));
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(EXACT_INV_HC);
                    args.push(lr);
                    args.push(hc as u32);
                    args.push(t as u32);
                    args.push(hc_pf2_ks(t));
                }
                "ferrite_w85_hc_up_mix_pf4_quant_i8" => {
                    args.push(p(&scratch.hc_norm_bf16));
                    args.push(p(&scratch.hc_z_f32));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(EXACT_INV_HC);
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(n_hid);
                    args.push(hn);
                    args.push(lr);
                }
                // Wave 87: OutNorm elimination (scale-only RMSNorm + nonorm PF2/PF4).
                "ferrite_w87_hc_grouped_rmsnorm_scale_only" => {
                    args.push(p(&scratch.hc_stream));
                    args.push(p(&scratch.hc_norm_scales_f32));
                    args.push(EXACT_EPS);
                    args.push(n_hid);
                    args.push(hn);
                }
                "ferrite_w87_hc_down_inj_pf2_bal_nonorm" => {
                    args.push(p(&scratch.hc_stream));
                    args.push(p(&scratch.hc_norm_scales_f32));
                    args.push(norm_w);
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(w_inj);
                    args.push(p(&scratch.hc_pf2_part_f32));
                    args.push(p(&scratch.hc_z_f32));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64); // out_inj = nullptr
                    } else {
                        args.push(p(&scratch.hc_inj_f32));
                    }
                    args.push(EXACT_WADD);
                    args.push(EXACT_INV_HC);
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                    args.push(t as u32);
                    args.push(hc_pf2_ks(t));
                }
                "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm" => {
                    args.push(p(&scratch.hc_stream));
                    args.push(p(&scratch.hc_norm_scales_f32));
                    args.push(norm_w);
                    args.push(p(&scratch.hc_z_f32));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(p(&scratch.norm_i8));
                    args.push(p(&scratch.norm_scales));
                    args.push(EXACT_WADD);
                    args.push(EXACT_INV_HC);
                    args.push(if step.phase == PlanPhase::ExactFinalNorm {
                        EXACT_NO_FWHT
                    } else {
                        EXACT_DO_FWHT
                    });
                    args.push(n_hid);
                    args.push(hn);
                    args.push(lr);
                }
                // Wave 88: folded-norm prep + epilogue-scaled PF2 down (k_splits = 4 always).
                "ferrite_w88_hc_pf2_prep_fp8_norm" => {
                    args.push(w_down);
                    args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                    args.push(w_up);
                    args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                    args.push(norm_w);
                    args.push(EXACT_WADD);
                    args.push(w_inj);
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    args.push(p(&scratch.hc_pf2_w_up_bf16));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64);
                    } else {
                        args.push(p(&scratch.hc_pf2_w_inj_bf16));
                    }
                    args.push(hn);
                    args.push(lr);
                }
                "ferrite_w88_hc_down_inj_pf2_bal_folded" => {
                    args.push(p(&scratch.hc_stream));
                    args.push(p(&scratch.hc_norm_scales_f32));
                    args.push(p(&scratch.hc_pf2_w_down_bf16));
                    if step.phase == PlanPhase::ExactFinalNorm {
                        args.push(0u64);
                    } else {
                        args.push(p(&scratch.hc_pf2_w_inj_bf16));
                    }
                    args.push(p(&scratch.hc_pf2_part_f32));
                    args.push(hn);
                    args.push(lr);
                    args.push(hc as u32);
                    args.push(t as u32);
                    args.push(4u32);
                }
                other => panic!("exact HC read: {other}"),
            }
        }
        PlanPhase::ExactGdnInProj => {
            let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
            if step.kernel == "ferrite_w83_trellis_u5_decode_i8" {
                args.push(g.ssm_inz);
                args.push(p(&scratch.trellis_u5_decode_i8));
                args.push(n_hid);
                args.push(off.qkv_width as u32);
            } else if step.kernel == "ferrite_w83_dense_i8_rowscale_bf16_t128"
                || step.kernel == "ferrite_w88_dense_i8_rowscale_bf16_t128"
            {
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(p(&scratch.trellis_u5_decode_i8));
                args.push(bindings.scale_addr_or_fallback(g.ssm_inz, g.ssm_inz));
                args.push(p(&scratch.qkv_bf16));
                args.push(n_hid);
                args.push(off.qkv_width as u32);
            } else {
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(g.ssm_inz);
                args.push(bindings.scale_addr_or_fallback(g.ssm_inz, g.ssm_inz));
                args.push(p(&scratch.qkv_bf16));
                args.push(n_hid);
                args.push((off.qkv_width) as u32);
            }
        }
        PlanPhase::ExactGdnAbProj => {
            let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
            args.push(p(&scratch.hc_x_bf16));
            args.push(g.ssm_ab);
            // Wave 42C: the a/b rows ride the SHARED gdn_ab_f32 plane
            // for the spec tape too — the zero-replay gather commit no
            // longer reads them after the whole verify step, and the
            // tape's per-layer recurrent runs right after this layer's
            // projection (the rows are visible). The per-layer
            // gdn_ab_replay plane is gone.
            args.push(p(&scratch.gdn_ab_f32));
            args.push(n_hid);
            args.push(2 * n_v);
        }
        PlanPhase::ExactGdnConv => {
            let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
            let gdn_idx = (step.layer.unwrap() - step.layer.unwrap() / 4) as u64;
            if ctx.n_seqs > 1 {
                // Wave 30B: ONE multiseq launch (grid.z = n_seqs) replaces
                // the C per-token launches. UNOFFSET bases; the kernel adds
                // seq * x_row_stride (qkv row) / seq * hist_row_stride (the
                // per-seq history slot) / seq * n_channels (the conv output).
                let hist_stride_el = 3 * off.conv_ch;
                args.push(p(&scratch.qkv_bf16));
                args.push(g.ssm_conv1d);
                args.push(p(&scratch.gdn_conv_bias));
                args.push(
                    p(&scratch.gdn_conv_state_all) + gdn_idx * carved_ns * hist_stride_el * 2,
                );
                args.push(p(&scratch.gdn_conv_out));
                args.push(off.conv_ch as u32);
                args.push(off.qkv_width as u64);
                args.push(hist_stride_el as u64);
            } else {
                // Wave 29A: in batched decode mode the per-token conv steps
                // ARE the per-sequence launches (token_idx = sequence); the
                // conv history rolls per sequence. Chain mode: the history
                // slot follows `state_seq` (one chain prefill per sequence
                // rolls its OWN history; the default slot 0 keeps the shared
                // single-sequence behaviour).
                let hist_seq = if ctx.n_seqs > 1 { tok } else { ctx.state_seq as u64 };
                let hist = p(&scratch.gdn_conv_state_all)
                    + (gdn_idx * carved_ns + hist_seq) * hist_stride;
                let hist_el = 3 * off.conv_ch;
                if step.kernel == "ferrite_w81_gdn_wy_prep_c64" {
                    // Wave 81 Phase 3: 17-arg fused conv1d+SiLU + unit L2-norm + per-chunk C=64 f64 gate cumsum & beta.
                    let ab = p(&scratch.gdn_ab_f32) + seq * 2 * n_v as u64 * 4;
                    let a_log = p(&scratch.gdn_a_log_f32) + gdn_idx * n_v as u64 * 4;
                    let dt_bias = p(&scratch.gdn_dt_bias_f32) + gdn_idx * n_v as u64 * 4;
                    args.push(ctx.control_dev);
                    args.push(p(&scratch.qkv_bf16) + seq * qkv_row);
                    args.push(g.ssm_conv1d);
                    args.push(p(&scratch.gdn_conv_bias));
                    args.push(hist);
                    args.push(ab);
                    args.push(a_log);
                    args.push(dt_bias);
                    args.push(p(&scratch.gdn_conv_out) + seq * conv_row);
                    args.push(p(&scratch.gdn_wy_g_f32));
                    args.push(p(&scratch.gdn_wy_beta_f32));
                    args.push(off.qkv_width as u64);
                    args.push(off.conv_ch as u32);
                    args.push(ctx.cfg.n_k_heads as u32);
                    args.push(n_v);
                    args.push(EXACT_L2_EPS);
                    args.push(EXACT_SP_THR);
                } else if step.kernel == "ferrite_gdn_conv1d_silu_exact_spec" {
                    // Wave 34A: ONE launch covers the whole verify block —
                    // t_count = t tokens, the conv input rides the qkv_bf16
                    // plane (row pitch qkv_width), and the kernel stores the
                    // per-token post-history snapshots (slots 0..t-2) into
                    // [slot][gdn_idx][3][conv_ch] with the SAME addressing
                    // the old per-token launches used (the byte base keeps
                    // the gdn_idx * hist_el * 2 form; the slot stride is
                    // n_gdn * hist_el elements).
                    // Wave 38B: in multi-seq spec mode this launch covers
                    // ONE sequence's block — the base rides row
                    // `seq = s * DF_BLOCK` and t_count = the block length;
                    // the snapshot base adds the sequence's region stride.
                    // Wave 42C: the conv output rides the SHARED
                    // gdn_conv_out scratch plane (the zero-replay gather
                    // commit no longer reads it after the whole verify
                    // step), and the kernel walks
                    // seq = blockIdx.z — ONE launch (grid.z = C) covers
                    // ALL sequences' blocks in the parallel spec dispatch;
                    // chain mode keeps grid.z = 1. The trailing seq strides
                    // (element counts) carry the per-seq jumps; the row-0
                    // bases stay UNOFFSET in parallel mode.
                    let n_gdn = (0..ctx.cfg.n_layers)
                        .filter(|l| l % 4 != 3)
                        .count() as u64;
                    let parallel = ctx.spec_block > 0;
                    let row0 = if parallel { 0u64 } else { tok };
                    let t_count = if parallel { ctx.spec_block } else { t as u32 };
                    args.push(p(&scratch.qkv_bf16) + row0 * qkv_row);
                    args.push(g.ssm_conv1d);
                    args.push(p(&scratch.gdn_conv_bias));
                    args.push(hist);
                    args.push(p(&scratch.gdn_conv_out) + row0 * conv_row);
                    args.push(off.conv_ch as u32);
                    args.push(t_count); // t_count: the whole verify block
                    args.push(off.qkv_width as u64); // x_row_stride
                    let snaps = ctx.spec.map_or(0u64, |s| {
                        let seq_region =
                            if parallel { seq / DF_BLOCK as u64 } else { state_seq };
                        s.gdn_conv_snaps + seq_region * s.conv_region + gdn_idx * hist_el * 2
                    });
                    args.push(snaps);
                    args.push((n_gdn * hist_el) as u64); // snap_stride_el
                    // Wave 40A per-seq strides (elements; zero in chain
                    // mode, where blockIdx.z == 0 multiplies them away).
                    args.push(DF_BLOCK as u64 * off.qkv_width); // x_seq_stride
                    args.push(3 * off.conv_ch); // hist_seq_stride
                    args.push(ctx.spec.map_or(0u64, |s| s.conv_region / 2)); // snap_seq_stride
                    args.push(DF_BLOCK as u64 * off.conv_ch); // qkv_out_seq_stride
                } else {
                    args.push(p(&scratch.qkv_bf16) + tok * qkv_row);
                    args.push(g.ssm_conv1d);
                    args.push(p(&scratch.gdn_conv_bias));
                    args.push(hist);
                    args.push(p(&scratch.gdn_conv_out) + tok * conv_row);
                    args.push(off.conv_ch as u32);
                    args.push(1u32); // t_count: one token per launch
                }
            }
        }
        PlanPhase::ExactGdnRecurrent => {
            let gdn_idx = (step.layer.unwrap() - step.layer.unwrap() / 4) as u64;
            if matches!(
                step.kernel,
                "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
                    | "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
                    | "ferrite_w58_gdn_conv_recurrent_spec"
            ) {
                // Shared setup for the fused conv+recurrent spec kernels
                // (w58A D3 28-arg and w71B 29-arg + norm/gate/had/i8 epilogue).
                let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
                let n_gdn = (0..ctx.cfg.n_layers)
                    .filter(|l| l % 4 != 3)
                    .count() as u64;
                let hist_el = 3 * off.conv_ch;
                let state_stride_el = n_v as u64 * 128 * 128;
                let paged = scratch.shared_qsa_pool;
                let parallel = paged || ctx.spec_block > 0;
                let row0 = if parallel { 0u64 } else { tok };
                let hist = if paged {
                    // Wave 97: w90/w71 decode `slot = ferrite_ctrl_slot_id(ctrl, blockIdx.z)`
                    // and offset persistent conv_hist / conv_snap / state / state_snaps by `slot`.
                    p(&scratch.gdn_conv_state_all) + gdn_idx * carved_ns * hist_stride
                } else {
                    let hist_seq = if ctx.n_seqs > 1 { tok } else { ctx.state_seq as u64 };
                    p(&scratch.gdn_conv_state_all)
                        + (gdn_idx * carved_ns + hist_seq) * hist_stride
                };
                let conv_snaps = ctx.spec.map_or(0u64, |s| {
                    if paged {
                        s.gdn_conv_snaps + gdn_idx * hist_el * 2
                    } else {
                        let seq_region = if ctx.spec_block > 0 { seq / DF_BLOCK as u64 } else { state_seq };
                        s.gdn_conv_snaps + seq_region * s.conv_region + gdn_idx * hist_el * 2
                    }
                });
                let state = if parallel {
                    p(&scratch.gdn_state_all) + gdn_idx * carved_ns * state_stride
                } else {
                    p(&scratch.gdn_state_all) + (gdn_idx * carved_ns + state_seq) * state_stride
                };
                let ab = p(&scratch.gdn_ab_f32) + row0 * 2 * n_v as u64 * 4;
                let t_block = if ctx.spec_block > 0 {
                    ctx.spec_block as u64
                } else if paged {
                    (t / ctx.n_seqs.max(1)).max(1) as u64
                } else {
                    t as u64
                };
                let conv_snap_seq_stride = ctx.spec.map_or(0u64, |s| s.conv_region / 2);
                let a_log = p(&scratch.gdn_a_log_f32) + gdn_idx * n_v as u64 * 4;
                let dt_bias = p(&scratch.gdn_dt_bias_f32) + gdn_idx * n_v as u64 * 4;
                let state_snap_el_bytes =
                    if step.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap" {
                        2u64
                    } else {
                        4u64
                    };
                let state_snaps = ctx.spec.map_or(0u64, |s| {
                    s.gdn_state_snaps + gdn_idx * state_stride_el * state_snap_el_bytes
                });
                let snap_t_stride_el = n_gdn * state_stride_el;
                let seq_snap_stride = if paged {
                    // Fixed carved per-slot stride matches `enable_dflash2_spec`,
                    // `restore_spec_state_slots`, and `flush_gdn_snap_slot` across
                    // dynamic `block_len` changes (1..=DF_BLOCK).
                    (DF_BLOCK as u64 - 1) * n_gdn * state_stride_el
                } else {
                    t_block.saturating_sub(1) * n_gdn * state_stride_el
                };
                let x_seq_stride = if paged {
                    t_block * off.qkv_width
                } else {
                    DF_BLOCK as u64 * off.qkv_width
                };
                args.push(ctx.control_dev);
                args.push(p(&scratch.qkv_bf16) + row0 * qkv_row);
                args.push(g.ssm_conv1d);
                args.push(p(&scratch.gdn_conv_bias));
                args.push(hist);
                args.push(conv_snaps);
                args.push((n_gdn * hist_el) as u64); // conv_snap_stride_el
                args.push(off.qkv_width as u64); // x_row_stride
                args.push(x_seq_stride); // x_seq_stride
                if matches!(
                    step.kernel,
                    "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
                        | "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
                ) {
                    // Wave 71B: 29-arg fused conv + recurrent + gated RMSNorm +
                    // FWHT-128 + quant_i8 epilogue (writes norm_i8/norm_scales
                    // directly from LDS s_y; gdn_y_bf16 and gdn_conv_out skipped).
                    args.push(conv_snap_seq_stride);
                    args.push(off.conv_ch as u32);
                    args.push(p(&scratch.qkv_bf16) + row0 * qkv_row + off.conv_ch * 2); // z_bf16
                    args.push(ab);
                    args.push(a_log);
                    args.push(dt_bias);
                    args.push(state);
                    args.push(p(&scratch.gdn_ssm_norm_f32) + gdn_idx * 128 * 4); // norm_w
                    args.push(p(&scratch.norm_i8) + row0 * norm_row); // out_i8
                    args.push(p(&scratch.norm_scales) + row0 * scale_row); // out_scales
                    args.push(ctx.cfg.n_k_heads as u32);
                    args.push(EXACT_Q_SCALE);
                    args.push(EXACT_L2_EPS);
                    args.push(EXACT_SP_THR);
                    args.push(EXACT_EPS);
                    args.push(EXACT_ACT_SIGMOID);
                    args.push(state_snaps);
                    args.push(snap_t_stride_el);
                    args.push(seq_snap_stride);
                    args.push(t_block); // seq_tok_stride
                } else {
                    let orow = if parallel {
                        p(&scratch.gdn_y_bf16)
                    } else {
                        p(&scratch.gdn_y_bf16) + seq * y_row
                    };
                    args.push(hist_el as u64); // hist_seq_stride
                    args.push(conv_snap_seq_stride);
                    args.push(off.conv_ch as u32);
                    args.push(p(&scratch.qkv_bf16) + off.conv_ch * 2); // z (unused)
                    args.push(ab);
                    args.push(a_log);
                    args.push(dt_bias);
                    args.push(state);
                    args.push(orow);
                    args.push(ctx.cfg.n_k_heads as u32);
                    args.push(EXACT_Q_SCALE);
                    args.push(EXACT_L2_EPS);
                    args.push(EXACT_SP_THR);
                    args.push(state_snaps);
                    args.push(snap_t_stride_el); // snap_t_stride_el (f32)
                    args.push(t_block * 2 * n_v as u64); // seq_ab_stride (f32)
                    args.push(t_block * n_v as u64 * 128); // seq_y_stride (bf16)
                    args.push(state_stride_el); // seq_state_stride (f32)
                    args.push(seq_snap_stride); // seq_snap_stride
                }
            } else if step.kernel == "ferrite_w81_gdn_wy_kkt_c64" {
                // Wave 81 Phase 3: 8-arg C=64 chunked WY K@K^T + 64x64 lower-tri inverse.
                args.push(ctx.control_dev);
                args.push(p(&scratch.gdn_conv_out) + seq * conv_row);
                args.push(p(&scratch.gdn_wy_g_f32));
                args.push(p(&scratch.gdn_wy_beta_f32));
                args.push(p(&scratch.gdn_wy_a_bf16));
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(n_v);
                args.push(off.conv_ch as u32);
            } else if step.kernel == "ferrite_w81_gdn_wy_scan_c64"
                || step.kernel == "ferrite_w88_gdn_wy_scan_c64_v4"
            {
                // Wave 81 Phase 3 / Wave 88: 11-arg C=64 chunked WY scan + in-place FP32 state update.
                let state = p(&scratch.gdn_state_all)
                    + (gdn_idx * carved_ns + state_seq) * state_stride;
                args.push(ctx.control_dev);
                args.push(p(&scratch.gdn_conv_out) + seq * conv_row);
                args.push(p(&scratch.gdn_wy_g_f32));
                args.push(p(&scratch.gdn_wy_beta_f32));
                args.push(p(&scratch.gdn_wy_a_bf16));
                args.push(state);
                args.push(p(&scratch.gdn_y_bf16) + seq * y_row);
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(n_v);
                args.push(off.conv_ch as u32);
                args.push(EXACT_Q_SCALE);
            } else if step.kernel == "ferrite_w81_gdn_prefill_splitv" {
                // Wave 81 Phase 2: 16-arg 128-CTA split-V-row register-resident GDN prefill.
                let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
                let hist_seq = if ctx.n_seqs > 1 { tok } else { ctx.state_seq as u64 };
                let hist = p(&scratch.gdn_conv_state_all)
                    + (gdn_idx * carved_ns + hist_seq) * hist_stride;
                let state = p(&scratch.gdn_state_all)
                    + (gdn_idx * carved_ns + state_seq) * state_stride;
                let ab = p(&scratch.gdn_ab_f32) + seq * 2 * n_v as u64 * 4;
                let a_log = p(&scratch.gdn_a_log_f32) + gdn_idx * n_v as u64 * 4;
                let dt_bias = p(&scratch.gdn_dt_bias_f32) + gdn_idx * n_v as u64 * 4;
                args.push(ctx.control_dev);
                args.push(p(&scratch.qkv_bf16) + seq * qkv_row);
                args.push(g.ssm_conv1d);
                args.push(p(&scratch.gdn_conv_bias));
                args.push(hist);
                args.push(off.qkv_width as u64);
                args.push(off.conv_ch as u32);
                args.push(ab);
                args.push(a_log);
                args.push(dt_bias);
                args.push(state);
                args.push(p(&scratch.gdn_y_bf16) + seq * y_row);
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(EXACT_Q_SCALE);
                args.push(EXACT_L2_EPS);
                args.push(EXACT_SP_THR);
            } else if step.kernel == "ferrite_w81_gdn_prefill_fused" {
                // Wave 81: 21-arg register-resident fused GDN prefill kernel.
                let g = layer.and_then(|l| l.gdn).expect("GDN block on layer");
                let hist_seq = if ctx.n_seqs > 1 { tok } else { ctx.state_seq as u64 };
                let hist = p(&scratch.gdn_conv_state_all)
                    + (gdn_idx * carved_ns + hist_seq) * hist_stride;
                let state = p(&scratch.gdn_state_all)
                    + (gdn_idx * carved_ns + state_seq) * state_stride;
                let ab = p(&scratch.gdn_ab_f32) + seq * 2 * n_v as u64 * 4;
                let a_log = p(&scratch.gdn_a_log_f32) + gdn_idx * n_v as u64 * 4;
                let dt_bias = p(&scratch.gdn_dt_bias_f32) + gdn_idx * n_v as u64 * 4;
                args.push(ctx.control_dev);
                args.push(p(&scratch.qkv_bf16) + seq * qkv_row);
                args.push(g.ssm_conv1d);
                args.push(p(&scratch.gdn_conv_bias));
                args.push(hist);
                args.push(off.qkv_width as u64);
                args.push(off.conv_ch as u32);
                args.push(p(&scratch.qkv_bf16) + seq * qkv_row + off.conv_ch * 2);
                args.push(ab);
                args.push(a_log);
                args.push(dt_bias);
                args.push(state);
                args.push(p(&scratch.gdn_ssm_norm_f32) + gdn_idx * 128 * 4);
                args.push(p(&scratch.norm_i8) + seq * norm_row);
                args.push(p(&scratch.norm_scales) + seq * scale_row);
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(EXACT_Q_SCALE);
                args.push(EXACT_L2_EPS);
                args.push(EXACT_SP_THR);
                args.push(EXACT_EPS);
                args.push(EXACT_ACT_SIGMOID);
            } else if ctx.n_seqs > 1 {
                // Wave 30B: ONE multiseq launch (grid.z = n_seqs). The state
                // argument is the LAYER base (gdn_idx * carved_ns slots);
                // the kernel adds seq * state_stride. Every row plane is an
                // UNOFFSET base + a seq stride parameter.
                let ab_stride = 2 * n_v;
                let y_stride = n_v as u64 * 128;
                let state_stride_el = n_v as u64 * 128 * 128;
                let state =
                    p(&scratch.gdn_state_all) + gdn_idx * carved_ns * state_stride_el * 4;
                args.push(ctx.control_dev);
                args.push(p(&scratch.gdn_conv_out));
                args.push(p(&scratch.qkv_bf16) + off.conv_ch * 2); // z segment (unused by the body)
                args.push(p(&scratch.gdn_ab_f32));
                args.push(p(&scratch.gdn_a_log_f32) + gdn_idx as u64 * n_v as u64 * 4);
                args.push(p(&scratch.gdn_dt_bias_f32) + gdn_idx as u64 * n_v as u64 * 4);
                args.push(state);
                args.push(p(&scratch.gdn_y_bf16));
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(off.conv_ch as u32);
                args.push(EXACT_Q_SCALE);
                args.push(EXACT_L2_EPS);
                args.push(EXACT_SP_THR);
                args.push(ab_stride as u64);
                args.push(y_stride as u64);
                args.push(state_stride_el as u64);
            } else {
                // Wave 29A: chain mode — seq = 0, one state chain over T;
                // the state slot follows `state_seq` (the backend's
                // `seq_slot` during a chain prefill).
                let state = p(&scratch.gdn_state_all) + (gdn_idx * carved_ns + state_seq) * state_stride;
                let state_stride_el = n_v as u64 * 128 * 128;
                let spec_recurrent = step.kernel == "ferrite_gdn_recurrent_exact_spec";
                // Wave 42C: the spec recurrent reads the SHARED
                // gdn_conv_out / gdn_ab_f32 scratch planes (the zero-
                // replay gather commit no longer needs the per-layer
                // replay planes, and the tape's per-layer recurrent runs
                // right after that layer's conv/ab). The kernel walks
                // seq = blockIdx.z: the parallel multi-seq dispatch
                // passes UNOFFSET bases (the seq strides own the per-seq
                // jump); chain mode keeps the row bases verbatim.
                let parallel = spec_recurrent && ctx.spec_block > 0;
                let row0 = if parallel { 0u64 } else { seq };
                let conv_base = p(&scratch.gdn_conv_out) + row0 * conv_row;
                let ab_base = p(&scratch.gdn_ab_f32) + row0 * 2 * n_v as u64 * 4;
                args.push(ctx.control_dev);
                args.push(conv_base);
                args.push(p(&scratch.qkv_bf16) + seq * qkv_row + off.conv_ch * 2); // z segment
                args.push(ab_base);
                args.push(p(&scratch.gdn_a_log_f32) + gdn_idx as u64 * n_v as u64 * 4);
                args.push(p(&scratch.gdn_dt_bias_f32) + gdn_idx as u64 * n_v as u64 * 4);
                args.push(state);
                args.push(p(&scratch.gdn_y_bf16) + seq * y_row);
                args.push(ctx.cfg.n_k_heads as u32);
                args.push(off.conv_ch as u32);
                args.push(EXACT_Q_SCALE);
                args.push(EXACT_L2_EPS);
                args.push(EXACT_SP_THR);
                if spec_recurrent {
                    // Wave 42C: the snap7 ABI restores the snapshot trio
                    // (state_snaps, snap_t_stride_el, seq_snap_stride)
                    // AHEAD of the four trailing per-seq element strides.
                    // The snaps plane is [seq][t][n_gdn][state_el]; the
                    // per-layer launch adds the layer's state_el offset
                    // (the kernel walks t * (n_gdn * state_el) + the seq
                    // region). t_block is the per-seq verify block length
                    // (`spec_block` in multi-seq mode; in chain mode the
                    // tape width — grid.z == 1 there, so every stride term
                    // multiplies by seq == 0 and stays unused).
                    let t_block = if ctx.spec_block > 0 {
                        ctx.spec_block as u64
                    } else {
                        t64
                    };
                    let n_gdn = (0..ctx.cfg.n_layers)
                        .filter(|l| l % 4 != 3)
                        .count() as u64;
                    let snaps = ctx.spec.map_or(0u64, |s| {
                        s.gdn_state_snaps + gdn_idx * state_stride_el * 4
                    });
                    args.push(snaps);
                    args.push(n_gdn * state_stride_el); // snap_t_stride_el (f32)
                    args.push(t_block * off.conv_ch); // seq_qkv_stride (bf16)
                    args.push(t_block * 2 * n_v as u64); // seq_ab_stride (f32)
                    args.push(t_block * n_v as u64 * 128); // seq_y_stride (bf16)
                    args.push(state_stride_el); // seq_state_stride (f32)
                    args.push((t_block - 1) * n_gdn * state_stride_el); // seq_snap_stride
                }
            }
        }
        PlanPhase::ExactGdnNormGate => {
            let gdn_idx = (step.layer.unwrap() - step.layer.unwrap() / 4) as u64;
            if step.kernel == "ferrite_gdn_norm_gate_had_i8_batched" {
                // Wave 30B: the strided batched kernel — ONE launch covers
                // every token row (grid (n_v_heads, T, 1)); the plane row
                // pitches become kernel parameters (bit-exact per row).
                args.push(p(&scratch.gdn_y_bf16));
                args.push(p(&scratch.qkv_bf16) + off.conv_ch * 2); // z segment base (row 0)
                args.push(p(&scratch.gdn_ssm_norm_f32) + gdn_idx as u64 * 128 * 4);
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(n_v);
                args.push(EXACT_EPS);
                args.push(EXACT_ACT_SIGMOID);
                args.push(off.qkv_width as u64); // z row pitch (qkv_bf16 rows)
                args.push(off.norm_width as u64); // out_i8 row pitch (norm_width)
                args.push((off.norm_width / 128) as u64); // out_scales row pitch (f32)
            } else {
                args.push(p(&scratch.gdn_y_bf16) + tok * y_row);
                args.push(p(&scratch.qkv_bf16) + tok * qkv_row + off.conv_ch * 2);
                args.push(p(&scratch.gdn_ssm_norm_f32) + gdn_idx as u64 * 128 * 4);
                args.push(p(&scratch.norm_i8) + tok * norm_row);
                args.push(p(&scratch.norm_scales) + tok * scale_row);
                args.push(n_v);
                args.push(EXACT_EPS);
                args.push(EXACT_ACT_SIGMOID);
            }
        }
        PlanPhase::ExactGdnOutProj | PlanPhase::ExactQsaOutProj => {
            let w = if step.phase == PlanPhase::ExactGdnOutProj {
                layer.and_then(|l| l.gdn).expect("GDN block").ssm_out
            } else {
                layer.and_then(|l| l.qsa).expect("QSA block").attn_output
            };
            args.push(p(&scratch.norm_i8));
            args.push(p(&scratch.norm_scales));
            args.push(w);
            args.push(bindings.scale_addr_or_fallback(w, w));
            args.push(p(&scratch.hc_x_bf16));
            args.push((off.norm_width) as u32); // k_dim = 4096
            args.push(hidden as u32);
        }
        PlanPhase::ExactQsaQgProj => {
            let l = layer.expect("QSA layer");
            let q = l.qsa.expect("QSA block");
            if step.kernel == "ferrite_w83_trellis_u5_decode_i8" {
                args.push(q.attn_qg);
                args.push(p(&scratch.trellis_u5_decode_i8));
                args.push(n_hid);
                args.push(off.qsa_qg_width as u32);
            } else if step.kernel == "ferrite_w83_dense_i8_rowscale_bf16_t128"
                || step.kernel == "ferrite_w88_dense_i8_rowscale_bf16_t128"
            {
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(p(&scratch.trellis_u5_decode_i8));
                args.push(bindings.scale_addr_or_fallback(q.attn_qg, q.attn_qg));
                args.push(p(&scratch.qkv_bf16));
                args.push(n_hid);
                args.push(off.qsa_qg_width as u32);
            } else {
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(q.attn_qg);
                args.push(bindings.scale_addr_or_fallback(q.attn_qg, q.attn_qg));
                args.push(p(&scratch.qkv_bf16));
                args.push(n_hid);
                args.push(off.qsa_qg_width as u32);
            }
        }
        PlanPhase::ExactQsaKProj | PlanPhase::ExactQsaVProj => {
            let l = layer.expect("QSA layer");
            let q = l.qsa.expect("QSA block");
            if step.kernel == "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16" {
                // Wave 90: fused single-launch QSA K + V INT8 WMMA projection (11 args).
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(q.attn_k);
                args.push(bindings.scale_addr_or_fallback(q.attn_k, q.attn_k));
                args.push(q.attn_v);
                args.push(bindings.scale_addr_or_fallback(q.attn_v, q.attn_v));
                args.push(p(&scratch.qsa_k_bf16));
                args.push(p(&scratch.qsa_v_bf16));
                args.push(n_hid);
                args.push(n_kv as u32 * head_dim as u32);
                args.push(t as u32);
            } else {
                let w = if step.phase == PlanPhase::ExactQsaKProj {
                    q.attn_k
                } else {
                    q.attn_v
                };
                let out = if step.phase == PlanPhase::ExactQsaKProj {
                    p(&scratch.qsa_k_bf16)
                } else {
                    p(&scratch.qsa_v_bf16)
                };
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(w);
                args.push(bindings.scale_addr_or_fallback(w, w));
                args.push(out);
                args.push(n_hid);
                args.push(n_kv as u32 * head_dim as u32); // n_kv * head_dim = 512
            }
        }
        PlanPhase::ExactQsaQkNormRopeKv => {
            let qsa_idx = step.layer.unwrap() / 4;
            let heads = ctx.cfg.n_kv_heads as u64;
            let hd = ctx.cfg.head_dim as u64;
            // Wave 78A: the stride follows the CARVED page capacity
            // (`FERRITE_MAX_CONTEXT`), never the 256-page placeholder.
            let pages = scratch.qsa_pages.max(1) as u64;
            // Tier 3A completion: i4r pages carry hd/2-byte code rows and
            // two f32 scales per slot; i8 keeps hd-byte rows and one f32.
            let i4r = step.kernel.contains("_i4r");
            let page_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { hd / 2 } else { hd };
            let scale_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { 8 } else { 4 };
            if ctx.n_seqs > 1 && !scratch.shared_qsa_pool {
                // Wave 30B: ONE multiseq launch (grid.z = n_seqs). UNOFFSET
                // row planes + the LAYER pool base (the kernel adds
                // seq * pool_row BYTES / seq * scale_row f32 ELEMENTS).
                let pool_base = (qsa_idx as u64) * carved_ns;
                args.push(p(&scratch.qkv_bf16)); // qg_bf16 [n_seqs, 16, 512]
                args.push(p(&scratch.qsa_k_bf16));
                args.push(p(&scratch.qsa_v_bf16));
                args.push(p(&scratch.qsa_q_w_f32) + qsa_idx as u64 * hd * 4);
                args.push(p(&scratch.qsa_k_w_f32) + qsa_idx as u64 * hd * 4);
                args.push(p(&scratch.qsa_rope_cos));
                args.push(p(&scratch.qsa_rope_sin));
                args.push(p(&scratch.qsa_positions));
                args.push(p(&scratch.qsa_q_normed_bf16));
                args.push(p(&scratch.qsa_k_pages_all) + pool_base * page_layer);
                args.push(p(&scratch.qsa_k_scales_all) + pool_base * scale_layer);
                args.push(p(&scratch.qsa_v_pages_all) + pool_base * page_layer);
                args.push(p(&scratch.qsa_v_scales_all) + pool_base * scale_layer);
                args.push(p(&scratch.qsa_slot_to_page));
                args.push(EXACT_WADD);
                args.push(EXACT_EPS);
                args.push(ctx.cfg.n_heads as u32);
                args.push(ctx.cfg.n_kv_heads as u32);
                args.push(off.qsa_qg_width as u64); // qg_row (elements/seq)
                args.push((heads * hd) as u64); // kv_row (elements/seq)
                args.push((ctx.cfg.n_heads as u64) * hd as u64); // qn_row
                args.push(1u64); // pos_row (u32 elements/seq)
                args.push(1u64); // s2p_row (u32 elements/seq)
                args.push(page_layer as u64); // pool_row (BYTES/seq slot)
                args.push((scale_layer / 4) as u64); // scale_row (f32 ELEMENTS/seq slot)
                // Wave 40A: the token dimension. Lockstep batched decode
                // keeps one row per seq (grid.x = 1, tok_row = 1); the
                // multi-seq SPEC verify runs grid.x = DF_BLOCK with
                // tok_row = DF_BLOCK (row == seq * DF_BLOCK + tok).
                args.push(if ctx.spec_block > 0 { DF_BLOCK as u64 } else { 1 });
                args.push(ctx.cfg.rope_theta); // Wave 78A: on-the-fly RoPE theta
            } else {
                // Wave 29A / Wave 97: chain mode (or shared paged QSA pool with
                // `ns_qsa = 1` where `qsa_slot_to_page` carries physical pages).
                let pool = if scratch.shared_qsa_pool {
                    qsa_idx as u64
                } else {
                    (qsa_idx as u64) * carved_ns + state_seq
                };
                args.push(p(&scratch.qkv_bf16) + seq * qg_row); // qg_bf16 [T, 16, 512] interleaved
                args.push(p(&scratch.qsa_k_bf16) + seq * kv_row);
                args.push(p(&scratch.qsa_v_bf16) + seq * kv_row);
                args.push(p(&scratch.qsa_q_w_f32) + qsa_idx as u64 * hd * 4);
                args.push(p(&scratch.qsa_k_w_f32) + qsa_idx as u64 * hd * 4);
                args.push(p(&scratch.qsa_rope_cos));
                args.push(p(&scratch.qsa_rope_sin));
                args.push(p(&scratch.qsa_positions) + seq * 4);
                args.push(p(&scratch.qsa_q_normed_bf16) + seq * qn_row);
                args.push(p(&scratch.qsa_k_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_k_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_v_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_v_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_slot_to_page) + seq * 4);
                args.push(EXACT_WADD);
                args.push(EXACT_EPS);
                args.push(ctx.cfg.n_heads as u32);
                args.push(ctx.cfg.n_kv_heads as u32);
                args.push(ctx.cfg.rope_theta); // Wave 78A: on-the-fly RoPE theta
            }
        }
        PlanPhase::ExactQsaKvOnlyNormStore => {
            let qsa_idx = step.layer.unwrap() / 4;
            let heads = ctx.cfg.n_kv_heads as u64;
            let hd = ctx.cfg.head_dim as u64;
            let pages = scratch.qsa_pages.max(1) as u64;
            // Tier 3A completion: i4r code rows are hd/2 bytes with two f32
            // scales per slot (see the ExactQsaQkNormRopeKv branch).
            let i4r = step.kernel.contains("_i4r");
            let page_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { hd / 2 } else { hd };
            let scale_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { 8 } else { 4 };
            let pool = if scratch.shared_qsa_pool {
                qsa_idx as u64
            } else {
                (qsa_idx as u64) * carved_ns + state_seq
            };
            args.push(p(&scratch.qkv_bf16) + seq * qg_row);
            args.push(p(&scratch.qsa_k_bf16) + seq * kv_row);
            args.push(p(&scratch.qsa_v_bf16) + seq * kv_row);
            args.push(p(&scratch.qsa_q_w_f32) + qsa_idx as u64 * hd * 4);
            args.push(p(&scratch.qsa_k_w_f32) + qsa_idx as u64 * hd * 4);
            args.push(p(&scratch.qsa_rope_cos));
            args.push(p(&scratch.qsa_rope_sin));
            args.push(p(&scratch.qsa_positions) + seq * 4);
            args.push(p(&scratch.qsa_q_normed_bf16) + seq * qn_row);
            args.push(p(&scratch.qsa_k_pages_all) + pool * page_layer);
            args.push(p(&scratch.qsa_k_scales_all) + pool * scale_layer);
            args.push(p(&scratch.qsa_v_pages_all) + pool * page_layer);
            args.push(p(&scratch.qsa_v_scales_all) + pool * scale_layer);
            args.push(p(&scratch.qsa_slot_to_page) + seq * 4);
            args.push(EXACT_WADD);
            args.push(EXACT_EPS);
            args.push(0u32); // n_q_heads = 0: KV-only last-layer store skips q_proj/q_out
            args.push(ctx.cfg.n_kv_heads as u32);
            args.push(ctx.cfg.rope_theta);
        }
        PlanPhase::ExactQsaIdxKeyOnly => {
            let l = layer.expect("QSA layer");
            let qsa_w = l.qsa.expect("QSA block");
            let qsa_idx = (step.layer.unwrap() / 4) as u64;
            let max_pages = scratch.qsa_pages.max(1) as u32;
            if step.kernel == "ferrite_w97_qsa_index_bkey_update_paged_bf16" {
                let c = ctx.n_seqs.max(1);
                let tok_per_seq = (t / c).max(1) as u32;
                let tail_k_all_dev =
                    p(&scratch.qsa_idx_tail_k_all) + qsa_idx * carved_ns * (16 * 128 * 2);
                let blk_k_dev = p(&scratch.qsa_idx_blk_k_all)
                    + (if scratch.shared_qsa_pool {
                        qsa_idx
                    } else {
                        qsa_idx * carved_ns + state_seq
                    }) * (max_pages as u64)
                        * (128 * 2);
                args.push(p(&scratch.qsa_idx_qk_bf16));
                args.push(qsa_w.qsa_k_norm);
                args.push(p(&scratch.qsa_rope_cos));
                args.push(p(&scratch.qsa_rope_sin));
                args.push(p(&scratch.qsa_positions));
                args.push(tail_k_all_dev);
                args.push(blk_k_dev);
                args.push(p(&scratch.qsa_page_table_dev));
                args.push(ctx.control_dev);
                args.push(max_pages);
                args.push(tok_per_seq);
                args.push(max_pages);
                args.push(ctx.cfg.rope_theta);
                args.push(EXACT_EPS);
            } else {
                let slot_idx = qsa_idx * carved_ns + state_seq;
                let tail_k_dev = p(&scratch.qsa_idx_tail_k_all) + slot_idx * (16 * 128 * 2);
                let blk_k_dev = p(&scratch.qsa_idx_blk_k_all)
                    + (if scratch.shared_qsa_pool {
                        qsa_idx
                    } else {
                        slot_idx
                    }) * (max_pages as u64)
                        * (128 * 2);
                args.push(p(&scratch.qsa_idx_qk_bf16));
                args.push(qsa_w.qsa_k_norm);
                args.push(p(&scratch.qsa_rope_cos));
                args.push(p(&scratch.qsa_rope_sin));
                args.push(p(&scratch.qsa_positions) + seq * 4);
                args.push(tail_k_dev);
                args.push(blk_k_dev);
                args.push(t as u32);
                args.push(max_pages);
                args.push(ctx.cfg.rope_theta);
                args.push(EXACT_EPS);
            }
        }
        PlanPhase::ExactQsaAttn => {
            let qsa_idx = step.layer.unwrap() / 4;
            let heads = ctx.cfg.n_kv_heads as u64;
            let hd = ctx.cfg.head_dim as u64;
            // Wave 78A: the stride follows the CARVED page capacity.
            let pages = scratch.qsa_pages.max(1) as u64;
            // Tier 3A: i4r pages carry 128 B code rows (hd / 2) and two f32
            // scales per slot (8 B); i8 carries 256 B rows and one f32 (4 B).
            let i4r = step.kernel.contains("_i4r");
            let page_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { hd / 2 } else { hd };
            let scale_layer =
                pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * if i4r { 8 } else { 4 };
            if matches!(
                step.kernel,
                "ferrite_w97_attn_qsa_exact_i8_paged"
                    | "ferrite_w97_attn_qsa_splitkv4_i8_paged"
                    | "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged"
                    | "ferrite_w97_attn_qsa_pair_i8_lds_paged"
            ) {
                let pool = if scratch.shared_qsa_pool {
                    qsa_idx as u64
                } else {
                    (qsa_idx as u64) * carved_ns + state_seq
                };
                let pt_dev = p(&scratch.qsa_page_table_dev);
                let pt_stride = pages as u32;
                let tok_per_seq = if ctx.spec_block > 0 {
                    ctx.spec_block
                } else {
                    (t / ctx.n_seqs.max(1)).max(1) as u32
                };
                args.push(p(&scratch.qsa_q_normed_bf16) + seq * qn_row);
                args.push(p(&scratch.qkv_bf16) + seq * qg_row);
                args.push(p(&scratch.qsa_k_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_k_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_v_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_v_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_selected_pages) + seq * sel_stride);
                args.push(p(&scratch.qsa_num_sel_pages) + seq * 4);
                args.push(p(&scratch.qsa_positions) + seq * 4);
                args.push(p(&scratch.norm_i8) + seq * norm_row);
                args.push(p(&scratch.norm_scales) + seq * scale_row);
                args.push(EXACT_ATTN_SCALE);
                if step.kernel == "ferrite_w97_attn_qsa_pair_i8_lds_paged" {
                    args.push(t as u32);
                }
                args.push(pt_dev);
                args.push(ctx.control_dev);
                args.push(pt_stride);
                if matches!(
                    step.kernel,
                    "ferrite_w97_attn_qsa_exact_i8_paged"
                        | "ferrite_w97_attn_qsa_splitkv4_i8_paged"
                ) {
                    args.push(tok_per_seq);
                }
            } else if ctx.n_seqs > 1 {
                // Wave 30B: ONE multiseq launch (grid.z = n_seqs); UNOFFSET
                // bases + the kernel's seq strides (out_i8 = norm_i8,
                // out_scales = norm_scales rows).
                let pool_base = (qsa_idx as u64) * carved_ns;
                args.push(p(&scratch.qsa_q_normed_bf16));
                args.push(p(&scratch.qkv_bf16)); // qg_bf16 (the gate half)
                args.push(p(&scratch.qsa_k_pages_all) + pool_base * page_layer);
                args.push(p(&scratch.qsa_k_scales_all) + pool_base * scale_layer);
                args.push(p(&scratch.qsa_v_pages_all) + pool_base * page_layer);
                args.push(p(&scratch.qsa_v_scales_all) + pool_base * scale_layer);
                args.push(p(&scratch.qsa_selected_pages));
                args.push(p(&scratch.qsa_num_sel_pages));
                args.push(p(&scratch.qsa_positions));
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(EXACT_ATTN_SCALE);
                args.push((ctx.cfg.n_heads as u64) * hd); // qn_row (elements/seq)
                args.push(off.qsa_qg_width as u64); // qg_row (elements/seq)
                args.push(EXACT_QSA_SELECTED_STRIDE as u64); // sel_row (i32/seq)
                args.push(1u64); // perseq_row (u32/seq)
                args.push(page_layer as u64); // pool_row (BYTES/seq slot)
                args.push((scale_layer / 4) as u64); // scale_row (f32 ELEMENTS/seq slot)
                args.push(off.norm_width as u64); // norm_row (BYTES/seq out_i8 row)
                args.push((off.norm_width / 128) as u64); // scales_row (f32/seq row)
                // Wave 40A: the token dimension (see the QK-norm branch).
                args.push(if ctx.spec_block > 0 { DF_BLOCK as u64 } else { 1 });
            } else {
                let pool = (qsa_idx as u64) * carved_ns + state_seq;
                args.push(p(&scratch.qsa_q_normed_bf16) + seq * qn_row);
                args.push(p(&scratch.qkv_bf16) + seq * qg_row); // qg_bf16 (the gate half)
                args.push(p(&scratch.qsa_k_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_k_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_v_pages_all) + pool * page_layer);
                args.push(p(&scratch.qsa_v_scales_all) + pool * scale_layer);
                args.push(p(&scratch.qsa_selected_pages) + seq * sel_stride);
                args.push(p(&scratch.qsa_num_sel_pages) + seq * 4);
                args.push(p(&scratch.qsa_positions) + seq * 4);
                args.push(p(&scratch.norm_i8) + seq * norm_row);
                args.push(p(&scratch.norm_scales) + seq * scale_row);
                args.push(EXACT_ATTN_SCALE);
                if step.kernel == "ferrite_w81_attn_qsa_pair_i8"
                    || step.kernel == "ferrite_w88_attn_qsa_pair_i8_lds"
                {
                    args.push(t as u32);
                }
            }
        }
        PlanPhase::ExactHcWriteResidual => {
            args.push(p(&scratch.hc_stream));
            args.push(p(&scratch.hc_x_bf16));
            args.push(p(&scratch.hc_inj_f32));
            args.push(hidden as u32);
        }
        // Wave 29A: the fused bf16 residual write + the FFN read's grouped
        // RMSNorm (ferrite_perf_fused.hip signature: res, y, inj, norm_w,
        // out_norm, eps, wadd, n, hn = 9 args). The norm gain is the FFN
        // read's `ffn_hc_norm`; the residual update is bit-exact vs
        // `ferrite_hc_write_residual_tok` + `ferrite_hc_grouped_rmsnorm_f32`.
        PlanPhase::ExactHcWriteAndGroupedRmsnorm => {
            let l = layer.expect("layer");
            if matches!(
                step.kernel,
                "ferrite_w71_hc_write_bf16_norm_read_fused"
                    | "ferrite_w75_hc_write_bf16_norm_read_fused_pf"
                    | "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
            ) {
                args.push(p(&scratch.hc_stream));
                args.push(p(&scratch.hc_x_bf16));
                args.push(p(&scratch.hc_inj_f32));
                args.push(l.hc.ffn_hc_norm);
                args.push(p(&scratch.hc_norm_bf16));
                args.push(l.hc.ffn_hc_down);
                args.push(bindings.scale_addr_or_fallback(l.hc.ffn_hc_down, l.hc.ffn_hc_down));
                args.push(l.hc.ffn_hc_inject);
                args.push(p(&scratch.hc_z_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(l.hc.ffn_hc_up);
                args.push(bindings.scale_addr_or_fallback(l.hc.ffn_hc_up, l.hc.ffn_hc_up));
                args.push(p(&scratch.hc_x_bf16));
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(p(&scratch.hc_barrier));
                args.push(EXACT_EPS);
                args.push(EXACT_WADD);
                args.push(EXACT_DO_FWHT);
                args.push(EXACT_INV_HC);
                args.push(n_hid);
                args.push(hn);
                args.push(lr);
                args.push(hc as u32);
                if step.kernel == "ferrite_w75_hc_write_bf16_norm_read_fused_pf" {
                    let pf0_bytes = if l.router_w != 0 {
                        (256 * hidden * 2) as u32
                    } else {
                        0u32
                    };
                    let pf1_bytes = if l.shared_exp_w != 0 {
                        (2 * MOE_INTER_DIM_EXACT as u64 * hidden) as u32
                    } else {
                        0u32
                    };
                    args.push(l.router_w);
                    args.push(pf0_bytes);
                    args.push(l.shared_exp_w);
                    args.push(pf1_bytes);
                }
            } else if step.kernel == "ferrite_w87_hc_write_attn_scale_1cta" {
                args.push(p(&scratch.hc_stream));
                args.push(p(&scratch.hc_x_bf16));
                args.push(p(&scratch.hc_inj_f32));
                args.push(p(&scratch.hc_norm_scales_f32));
                args.push(EXACT_EPS);
                args.push(n_hid);
                args.push(hn);
            } else {
                args.push(p(&scratch.hc_stream));
                args.push(p(&scratch.hc_x_bf16));
                args.push(p(&scratch.hc_inj_f32));
                args.push(l.hc.ffn_hc_norm);
                args.push(p(&scratch.hc_norm_bf16));
                args.push(EXACT_EPS);
                args.push(EXACT_WADD);
                args.push(n_hid);
                args.push(hn);
            }
        }
        // Wave 29A: the fused f32 residual write + the NEXT read's grouped
        // RMSNorm (res, moe_slot, y_b, inj, norm_w, out_norm, eps, wadd, n,
        // hn, top_k = 11 args). Wave 32B: y_a is the per-slot plane — the
        // kernel folds the token's top_k slot rows in strict ascending order
        // (the deleted ExactMoeZero accumulator no longer exists). The head
        // fusion (layer Some(l)) reads layer `l`'s `attn_hc_norm`; the tail
        // fusion (layer None) reads `output_hc_norm`. y_b is non-null here
        // (shared-expert down).
        PlanPhase::ExactHcWriteF32AndGroupedRmsnorm => {
            let (moe_ptr, moe_topk) = if ctx.pk_moe && t <= 16 {
                (p(&scratch.moe_combined_f32), 1u32)
            } else {
                (p(&scratch.moe_slot_f32), ctx.cfg.experts_top_k as u32)
            };
            if matches!(
                step.kernel,
                "ferrite_w71_hc_write_f32_norm_read_fused"
                    | "ferrite_w75_hc_write_f32_norm_read_fused_pf"
                    | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
            ) {
                let (norm_w, w_down, w_inj, w_up, is_tail) = match &layer {
                    Some(l) => (
                        l.hc.attn_hc_norm,
                        l.hc.attn_hc_down,
                        l.hc.attn_hc_inject,
                        l.hc.attn_hc_up,
                        false,
                    ),
                    None => (
                        bindings.output_hc_norm,
                        bindings.output_hc_down,
                        0u64,
                        bindings.output_hc_up,
                        true,
                    ),
                };
                args.push(p(&scratch.hc_stream));
                args.push(moe_ptr);
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(norm_w);
                args.push(p(&scratch.hc_norm_bf16));
                args.push(w_down);
                args.push(bindings.scale_addr_or_fallback(w_down, w_down));
                args.push(w_inj);
                args.push(p(&scratch.hc_z_f32));
                args.push(if is_tail { 0u64 } else { p(&scratch.hc_inj_f32) });
                args.push(w_up);
                args.push(bindings.scale_addr_or_fallback(w_up, w_up));
                args.push(p(&scratch.hc_x_bf16));
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(p(&scratch.hc_barrier));
                args.push(EXACT_EPS);
                args.push(EXACT_WADD);
                args.push(if is_tail { EXACT_NO_FWHT } else { EXACT_DO_FWHT });
                args.push(EXACT_INV_HC);
                args.push(n_hid);
                args.push(hn);
                args.push(lr);
                args.push(hc as u32);
                args.push(moe_topk);
                if step.kernel == "ferrite_w75_hc_write_f32_norm_read_fused_pf" {
                    let (pf0_ptr, pf0_bytes, pf1_ptr, pf1_bytes) = match &layer {
                        Some(l) => {
                            let attn_or_gdn_w = match (&l.gdn, &l.qsa) {
                                (Some(g), _) => g.ssm_inz,
                                (None, Some(q)) => q.attn_qg,
                                _ => 0u64,
                            };
                            (
                                attn_or_gdn_w,
                                if attn_or_gdn_w != 0 { 2 * 1024 * 1024u32 } else { 0u32 },
                                l.hc.ffn_hc_down,
                                if l.hc.ffn_hc_down != 0 { 512 * 1024u32 } else { 0u32 },
                            )
                        }
                        None => (
                            bindings.lm_head,
                            if bindings.lm_head != 0 { 2 * 1024 * 1024u32 } else { 0u32 },
                            0u64,
                            0u32,
                        ),
                    };
                    args.push(pf0_ptr);
                    args.push(pf0_bytes);
                    args.push(pf1_ptr);
                    args.push(pf1_bytes);
                }
            } else if step.kernel == "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta" {
                let norm_w = match step.layer {
                    Some(l) => bindings.layers[l].hc.attn_hc_norm,
                    None => bindings.output_hc_norm,
                };
                args.push(p(&scratch.hc_stream));
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(norm_w);
                args.push(p(&scratch.hc_norm_bf16));
                args.push(EXACT_EPS);
                args.push(EXACT_WADD);
                args.push(n_hid);
                args.push(hn);
            } else if step.kernel == "ferrite_w87_hc_write_bf16_slots_scale_1cta"
                || step.kernel == "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
            {
                args.push(p(&scratch.hc_stream));
                args.push(moe_ptr);
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(p(&scratch.hc_norm_scales_f32));
                args.push(EXACT_EPS);
                args.push(n_hid);
                args.push(hn);
                args.push(moe_topk);
            } else {
                let norm_w = match step.layer {
                    Some(l) => bindings.layers[l].hc.attn_hc_norm,
                    None => bindings.output_hc_norm,
                };
                args.push(p(&scratch.hc_stream));
                args.push(moe_ptr);
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(norm_w);
                args.push(p(&scratch.hc_norm_bf16));
                args.push(EXACT_EPS);
                args.push(EXACT_WADD);
                args.push(n_hid);
                args.push(hn);
                args.push(moe_topk);
            }
        }
        // Wave 29A: the on-GPU MoE group builder (router_ids,
        // router_weights, grp_exp_ids, grp_counts, grp_tok_ids,
        // grp_out_slots, grp_weights, n_tokens, max_groups = 9 args).
        // `max_groups = T * top_k` (the fixed grid.y = max_groups grouped
        // launches carry trailing count=0 groups).
        PlanPhase::ExactMoeBuildGroups => {
            let _ = layer;
            if step.kernel == "ferrite_w90_router_topk8_buildgrp_from_logits" {
                // Wave 90: softmax + top-8 + group builder from FP32 router logits (10 args).
                // Reuses `moe_slot_f32` ([T * 8, 2048] f32, dead until ExactMoeDown).
                args.push(p(&scratch.moe_slot_f32));
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_tok_ids));
                args.push(p(&scratch.grp_out_slots));
                args.push(p(&scratch.grp_weights));
                args.push(t as u32);
                args.push(exact_moe_max_groups(t as c_uint));
            } else {
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_tok_ids));
                args.push(p(&scratch.grp_out_slots));
                args.push(p(&scratch.grp_weights));
                args.push(t as u32);
                let mg = if step.kernel == "ferrite_w83_moe_build_groups_m128_fast" {
                    exact_moe_max_groups_m128(t as c_uint)
                } else if step.kernel == "ferrite_w82_moe_build_groups_m64_fast" {
                    exact_moe_max_groups_m64(t as c_uint)
                } else {
                    exact_moe_max_groups(t as c_uint)
                };
                args.push(mg);
            }
        }
        PlanPhase::ExactRouter => {
            let l = layer.expect("layer");
            if step.kernel == "ferrite_w90_router_scores_e32_bf16" {
                // Wave 90: stage-1 BF16 router scoring -> FP32 logits in dead `moe_slot_f32` (5 args).
                args.push(p(&scratch.hc_x_bf16));
                args.push(l.router_w);
                args.push(p(&scratch.moe_slot_f32));
                args.push(n_hid);
                args.push(ctx.cfg.n_experts as u32);
            } else if step.kernel == "ferrite_w90_router_topk8_buildgrp_from_logits" {
                args.push(p(&scratch.moe_slot_f32));
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_tok_ids));
                args.push(p(&scratch.grp_out_slots));
                args.push(p(&scratch.grp_weights));
                args.push(t as u32);
                args.push(exact_moe_max_groups(t as c_uint));
            } else if step.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp" {
                // Wave 91: 32-CTA split-K=2 BF16 WMMA router + single-CTA softmax/top8/buildgrp (14 args).
                // Reuses `moe_slot_f32` ([2, T, 256] f32 scratch logits, dead until ExactMoeDown)
                // and the self-resetting `moe_barrier` (zero-filled at startup).
                args.push(p(&scratch.hc_x_bf16));
                args.push(l.router_w);
                args.push(p(&scratch.moe_slot_f32));
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_tok_ids));
                args.push(p(&scratch.grp_out_slots));
                args.push(p(&scratch.grp_weights));
                args.push(p(&scratch.moe_barrier));
                args.push(n_hid);
                args.push(t as u32);
                args.push(exact_moe_max_groups(t as c_uint));
            } else {
                args.push(p(&scratch.hc_x_bf16));
                args.push(l.router_w);
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                if step.kernel == "ferrite_router_topk8_fused_buildgrp" {
                    // Wave 48A: the fused router + grouped-M16 builder — the
                    // five descriptor planes, the 8-B arrive/depart barrier
                    // plane (zero-filled once at startup; the kernel's last
                    // leaver resets both words, so hipGraph replays work
                    // across unlimited steps), then hidden / n_tokens /
                    // max_groups (= T * top_k, the fixed-grid.y contract).
                    args.push(p(&scratch.grp_exp_ids));
                    args.push(p(&scratch.grp_counts));
                    args.push(p(&scratch.grp_tok_ids));
                    args.push(p(&scratch.grp_out_slots));
                    args.push(p(&scratch.grp_weights));
                    args.push(p(&scratch.moe_barrier));
                    args.push(n_hid);
                    args.push(t as u32);
                    args.push((t * ctx.cfg.experts_top_k) as u32);
                } else if step.kernel == "ferrite_w83_router_topk8_wmma_t16" {
                    args.push(n_hid);
                    args.push(t as u32);
                } else {
                    args.push(n_hid);
                }
            }
        }
        PlanPhase::ExactMoeGateUp => {
            let l = layer.expect("layer");
            if matches!(
                step.kernel,
                "ferrite_pk_moe_u4_t8" | "ferrite_pk_moe_u4_t8_pf" | "ferrite_w92_pk_moe_u4_lowt"
            ) {
                let layer_idx = step.layer.expect("layer");
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(l.moe_gate_up_base);
                args.push(bindings.scale_addr_or_fallback(
                    l.moe_gate_up_base,
                    l.moe_gate_up_base,
                ));
                args.push(l.moe_down_base);
                args.push(bindings.scale_addr_or_fallback(
                    l.moe_down_base,
                    l.moe_down_base,
                ));
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_tok_ids));
                args.push(p(&scratch.grp_out_slots));
                args.push(p(&scratch.grp_weights));
                args.push(p(&scratch.moe_mid_bf16));
                args.push(p(&scratch.moe_slot_f32));
                args.push(p(&scratch.moe_combined_f32));
                args.push(p(&scratch.pk_moe_barrier));
                args.push(n_hid);
                args.push(MOE_INTER_DIM_EXACT);
                args.push(hidden as u32);
                args.push(bindings.moe_gate_up_stride_bytes);
                args.push(bindings.moe_down_stride_bytes);
                args.push(t as u32);
                args.push(ctx.cfg.experts_top_k as u32);
                args.push((t * ctx.cfg.experts_top_k) as u32);
                if step.kernel == "ferrite_pk_moe_u4_t8_pf" {
                    let pf0_ptr = bindings
                        .layers
                        .get(layer_idx + 1)
                        .map_or(bindings.output_hc_down, |nl| nl.hc.attn_hc_down);
                    let pf0_bytes = if pf0_ptr != 0 { 512 * 1024u32 } else { 0u32 };
                    args.push(pf0_ptr);
                    args.push(pf0_bytes);
                }
            } else {
                args.push(p(&scratch.norm_i8));
                args.push(p(&scratch.norm_scales));
                args.push(l.moe_gate_up_base);
                args.push(bindings.scale_addr_or_fallback(
                    l.moe_gate_up_base,
                    l.moe_gate_up_base,
                ));
                args.push(0u64); // colf = nullptr -> the kernel folds 1.0f
                if step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact"
                    || step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w"
                    || step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32"
                    || step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16"
                    || step.kernel == "ferrite_w65_moe_dotrun_gate_up"
                    || step.kernel == "ferrite_w75_moe_dotrun_gate_up_pf"
                    || step.kernel == "ferrite_w92_moe_dotrun_gate_up"
                    || step.kernel == "ferrite_w81_moe_dotrun_gu_kw1"
                    || step.kernel == "ferrite_w81_moe_dotrun_gu_kw1_pf"
                    || step.kernel == "ferrite_w82_moe_dotrun_gu_m64"
                    || step.kernel == "ferrite_w83_moe_dotrun_gu_m128"
                    || step.kernel == "ferrite_w84_moe_dotrun_gu_m64_split_bf16"
                    || step.kernel == "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
                    || step.kernel == "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
                {
                    args.push(p(&scratch.grp_exp_ids));
                    args.push(p(&scratch.grp_counts));
                    args.push(p(&scratch.grp_tok_ids));
                    args.push(p(&scratch.grp_out_slots));
                } else {
                    args.push(p(&scratch.router_ids));
                    args.push(p(&scratch.slot_tok_ids));
                }
                if step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16"
                    || step.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32"
                    || step.kernel == "ferrite_w65_moe_dotrun_gate_up"
                    || step.kernel == "ferrite_w75_moe_dotrun_gate_up_pf"
                    || step.kernel == "ferrite_w92_moe_dotrun_gate_up"
                    || step.kernel == "ferrite_w81_moe_dotrun_gu_kw1"
                    || step.kernel == "ferrite_w81_moe_dotrun_gu_kw1_pf"
                    || step.kernel == "ferrite_w82_moe_dotrun_gu_m64"
                    || step.kernel == "ferrite_w83_moe_dotrun_gu_m128"
                    || step.kernel == "ferrite_w84_moe_dotrun_gu_m64_split_bf16"
                    || step.kernel == "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
                    || step.kernel == "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
                {
                    args.push(p(&scratch.moe_mid_bf16));
                } else {
                    args.push(p(&scratch.moe_mid_i8));
                    args.push(p(&scratch.moe_mid_scales));
                }
                args.push(n_hid);
                args.push(MOE_INTER_DIM_EXACT);
                args.push(bindings.moe_gate_up_stride_bytes);
            }
        }
        PlanPhase::ExactMoeGateUpFwq => {
            // Wave 50A: the decoupled gate_up epilogue — mid_bf16 -> the
            // rotated mid_i8 + mid_scales planes the down kernel reads.
            args.push(p(&scratch.moe_mid_bf16));
            args.push(p(&scratch.moe_mid_i8));
            args.push(p(&scratch.moe_mid_scales));
            args.push(MOE_INTER_DIM_EXACT);
        }
        PlanPhase::ExactMoeDown => {
            let l = layer.expect("layer");
            args.push(p(&scratch.moe_mid_i8));
            args.push(p(&scratch.moe_mid_scales));
            args.push(l.moe_down_base);
            args.push(bindings.scale_addr_or_fallback(l.moe_down_base, l.moe_down_base));
            args.push(0u64); // colf = nullptr
            if step.kernel == "ferrite_moe_trellis_u4_down_grouped_m16_exact"
                || step.kernel == "ferrite_w65_moe_dotrun_down"
                || step.kernel == "ferrite_w75_moe_dotrun_down_pf"
                || step.kernel == "ferrite_w92_moe_dotrun_down"
                || step.kernel == "ferrite_w82_moe_dotrun_dn_m64"
                || step.kernel == "ferrite_w83_moe_dotrun_dn_m128"
                || step.kernel == "ferrite_w84_moe_dotrun_dn_m64_atomic"
                || step.kernel == "ferrite_w84_moe_dotrun_dn_m128_atomic"
                || step.kernel == "ferrite_w85_moe_dotrun_dn_m64_bf16"
                || step.kernel == "ferrite_w85_moe_dotrun_dn_m128_bf16"
                || step.kernel == "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
                || step.kernel == "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic"
            {
                // Wave 29A: grp_in_slots == grp_out_slots (slot ids), the
                // router weights ride the descriptor plane; Wave 32B: the
                // weighted PLAIN store epilogue writes the per-slot plane
                // (zero atomics; grp_tok_ids is ABI-only now, omitted in w85/w88 nt).
                args.push(p(&scratch.grp_exp_ids));
                args.push(p(&scratch.grp_counts));
                args.push(p(&scratch.grp_out_slots));
                if !matches!(
                    step.kernel,
                    "ferrite_w85_moe_dotrun_dn_m64_bf16"
                        | "ferrite_w85_moe_dotrun_dn_m128_bf16"
                        | "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
                ) {
                    args.push(p(&scratch.grp_tok_ids));
                }
                args.push(p(&scratch.grp_weights));
            } else {
                args.push(p(&scratch.router_ids));
                args.push(p(&scratch.router_weights));
                args.push(p(&scratch.slot_tok_ids));
            }
            if matches!(
                step.kernel,
                "ferrite_w84_moe_dotrun_dn_m64_atomic" | "ferrite_w84_moe_dotrun_dn_m128_atomic"
            ) {
                args.push(p(&scratch.shexp_down_f32));
            } else if step.kernel == "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic" {
                args.push(p(&scratch.moe_combined_f32));
            } else {
                args.push(p(&scratch.moe_slot_f32));
            }
            args.push(hidden as u32);
            args.push(MOE_INTER_DIM_EXACT);
            args.push(bindings.moe_down_stride_bytes);
        }
        PlanPhase::ExactShexpGate => {
            let l = layer.expect("layer");
            args.push(p(&scratch.hc_x_bf16));
            args.push(l.ffn_gate_shexp);
            args.push(p(&scratch.shexp_gate_f32));
            args.push(n_hid);
        }
        PlanPhase::ExactShexpGateUp => {
            let l = layer.expect("layer");
            args.push(p(&scratch.norm_i8));
            args.push(p(&scratch.norm_scales));
            args.push(l.shared_exp_w);
            args.push(bindings.scale_addr_or_fallback(l.shared_exp_w, l.shared_exp_w));
            if step.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16" {
                // Wave 91: T<=16 INT8 WMMA shexp gate+up+sigmoid+SiLU -> mid_f32 [T, 512] (11 args).
                // Reuses `qkv_bf16` (dead during FFN, >= T * 24 KiB, 100% disjoint from `moe_*`
                // so `graph_fork` aux_stream stays race-free).
                args.push(p(&scratch.hc_x_bf16));
                args.push(l.ffn_gate_shexp);
                args.push(p(&scratch.shexp_gate_f32));
                args.push(p(&scratch.qkv_bf16));
                args.push(n_hid);
                args.push(MOE_INTER_DIM_EXACT);
            } else {
                // Wave 52A D3: the fused twin takes the RAW gate inputs
                // (hc_x_bf16 + ffn_gate_shexp) and WRITES the scalar plane
                // itself; the batched twin reads the pre-computed plane.
                if step.kernel == "ferrite_shexp_i8_gate_up_silu_had_fused" {
                    args.push(p(&scratch.hc_x_bf16));
                    args.push(l.ffn_gate_shexp);
                }
                args.push(p(&scratch.shexp_gate_f32));
                // The shared-expert slot rides the LAST mid row (token T*top_k).
                args.push(p(&scratch.moe_mid_i8) + (t64 * ctx.cfg.experts_top_k as u64) * MOE_INTER_DIM_EXACT as u64);
                args.push(
                    p(&scratch.moe_mid_scales)
                        + (t64 * ctx.cfg.experts_top_k as u64) * (MOE_INTER_DIM_EXACT / 128) as u64 * 4,
                );
                args.push(n_hid);
                args.push(MOE_INTER_DIM_EXACT);
            }
        }
        PlanPhase::ExactShexpDown => {
            let l = layer.expect("layer");
            if step.kernel == "ferrite_w91_shexp_fwht_down_f32_wmma_t16" {
                // Wave 91: reads `mid_f32` ([T, 512] FP32) from `qkv_bf16` (written by
                // `ferrite_w91_shexp_gate_up_silu_wmma_t16`), applies in-register FWHT-128 + i8 quant,
                // and computes INT8 WMMA down -> `shexp_down_f32` (7 args).
                args.push(p(&scratch.qkv_bf16));
                args.push(l.ffn_down_shexp);
                args.push(bindings.scale_addr_or_fallback(l.ffn_down_shexp, l.ffn_down_shexp));
                args.push(p(&scratch.shexp_down_f32));
                args.push(MOE_INTER_DIM_EXACT);
                args.push(hidden as u32);
            } else {
                args.push(
                    p(&scratch.moe_mid_i8)
                        + (t64 * ctx.cfg.experts_top_k as u64) * MOE_INTER_DIM_EXACT as u64,
                );
                // The shared mid's per-row scales ride moe_mid_scales at the
                // shared-expert slot (Written there by ExactShexpGateUp).
                args.push(
                    p(&scratch.moe_mid_scales)
                        + (t64 * ctx.cfg.experts_top_k as u64) * (MOE_INTER_DIM_EXACT / 128) as u64 * 4,
                );
                args.push(l.ffn_down_shexp);
                args.push(bindings.scale_addr_or_fallback(l.ffn_down_shexp, l.ffn_down_shexp));
                args.push(p(&scratch.shexp_down_f32));
                args.push(MOE_INTER_DIM_EXACT);
                args.push(hidden as u32);
            }
        }
        PlanPhase::ExactHcWriteFfn => {
            if step.kernel == "ferrite_w84_hc_write_residual_f32_combined" {
                args.push(p(&scratch.hc_stream));
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(hidden as u32);
            } else {
                // Wave 32B: the slot-plane twin — the kernel folds the token's
                // top_k moe_slot_f32 rows in strict ascending order (6 args).
                let (moe_ptr, moe_topk) = if ctx.pk_moe && t <= 16 {
                    (p(&scratch.moe_combined_f32), 1u32)
                } else {
                    (p(&scratch.moe_slot_f32), ctx.cfg.experts_top_k as u32)
                };
                args.push(p(&scratch.hc_stream));
                args.push(moe_ptr);
                args.push(p(&scratch.shexp_down_f32));
                args.push(p(&scratch.hc_inj_f32));
                args.push(hidden as u32);
                args.push(moe_topk);
            }
        }
        PlanPhase::ExactLmHead if step.kernel == "ferrite_lm_head_i8p_screen" => {
            // Wave 75B/76A stage 1 — the screen: x_i8, x_scales, the 4+4
            // nibble plane region (hi plane first), the bf16 weight scales,
            // the upper-bound plane, the per-(token, chunk) max-upper
            // summary and the mapped max-lower state. The trailing t_total
            // rides is_batched_dense_kernel.
            args.push(p(&scratch.norm_i8));
            args.push(p(&scratch.norm_scales));
            args.push(p(&scratch.lm_head_i8p_bitplanes));
            args.push(bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head));
            args.push(p(&scratch.lm_head_i8p_upper));
            args.push(p(&scratch.lm_head_i8p_chunk_upper));
            args.push(p(&scratch.lm_head_i8p_state));
            args.push(hidden as u32);
            args.push(ctx.cfg.vocab_size as u32);
        }
        PlanPhase::ExactLmHead if step.kernel == "ferrite_lm_head_i8p_exact" => {
            // Wave 75B/76A stage 2 — the exact pass: the ORIGINAL i8 plane +
            // scales, the screen's upper bounds + chunk-max summary + state
            // + done counter, and the same [T, vocab/32] partial planes.
            args.push(p(&scratch.norm_i8));
            args.push(p(&scratch.norm_scales));
            args.push(bindings.lm_head);
            args.push(bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head));
            args.push(p(&scratch.lm_head_i8p_upper));
            args.push(p(&scratch.lm_head_i8p_chunk_upper));
            args.push(p(&scratch.lm_head_i8p_state));
            args.push(p(&scratch.lm_head_i8p_done));
            args.push(p(&scratch.lm_head_logits));
            args.push(p(&scratch.lm_head_ids));
            args.push(hidden as u32);
            args.push(ctx.cfg.vocab_size as u32);
        }
        PlanPhase::ExactLmHead => {
            args.push(p(&scratch.norm_i8));
            args.push(p(&scratch.norm_scales));
            args.push(bindings.lm_head);
            args.push(bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head));
            args.push(p(&scratch.lm_head_logits));
            args.push(p(&scratch.lm_head_ids));
            args.push(hidden as u32);
            args.push(ctx.cfg.vocab_size as u32);
        }
        // -- Wave 27A: the GPU PLE seam argument lists (the .hip
        // signatures of ferrite_ple_gpu.hip + ferrite_dense_trunk.hip pin the
        // counts; the ferrite_ple_gpu_parity launches pin the order). --
        PlanPhase::ExactPleQuant => {
            // ferrite_ple_fwht_quant_i8(e_bf16, out_i8, out_scales): 3 args.
            args.push(p(&scratch.ple_e_bf16));
            args.push(p(&scratch.ple_e_i8));
            args.push(p(&scratch.ple_e_scales));
        }
        PlanPhase::ExactPleKeyProj => {
            // ferrite_dense_i8_proj_bf16(x, xs, w, ws, out, k, out_dim): 7.
            let ple = bindings.ple.expect("PLE weight bindings on the seam");
            args.push(p(&scratch.ple_e_i8));
            args.push(p(&scratch.ple_e_scales));
            args.push(ple.key_w);
            args.push(bindings.scale_addr_or_fallback(ple.key_w, ple.key_w));
            args.push(p(&scratch.ple_k_bf16));
            args.push(PLE_EMBED_DIM as u32); // k_dim = 2048
            args.push(PLE_HN as u32); // out_dim = 4 * 2048 = 8192
        }
        PlanPhase::ExactPleValueProj => {
            let ple = bindings.ple.expect("PLE weight bindings on the seam");
            args.push(p(&scratch.ple_e_i8));
            args.push(p(&scratch.ple_e_scales));
            args.push(ple.value_w);
            args.push(bindings.scale_addr_or_fallback(ple.value_w, ple.value_w));
            args.push(p(&scratch.ple_v_bf16));
            args.push(PLE_EMBED_DIM as u32); // k_dim = 2048
            args.push(PLE_N_EMBD as u32); // out_dim = 2048
        }
        PlanPhase::ExactPleGate => {
            // ferrite_ple_gate_bf16(k, q, v, norm_key, norm_query, norm_conv,
            // gv, gvn): 8. q = the incoming wide residual = hc_stream.
            let ple = bindings.ple.expect("PLE weight bindings on the seam");
            args.push(p(&scratch.ple_k_bf16));
            args.push(p(&scratch.hc_stream));
            args.push(p(&scratch.ple_v_bf16));
            args.push(ple.norm_key);
            args.push(ple.norm_query);
            args.push(ple.norm_conv);
            args.push(p(&scratch.ple_gv_bf16));
            args.push(p(&scratch.ple_gvn_bf16));
        }
        PlanPhase::ExactPleConvInject => {
            // ferrite_ple_conv_inject_bf16(gv, gvn, conv_w, hist, h, t_len):
            // 6. h = hc_stream updated IN PLACE; hist rolls in place.
            // Wave 29A: chain mode walks all T rows on ONE launch (the
            // persistent history slot follows `state_seq`).
            // Wave 30B: batched mode runs ONE multiseq launch (grid.z =
            // n_seqs, t_len = 1 per sequence); the hist argument is the
            // plane base and the kernel adds seq * hist_row.
            let ple = bindings.ple.expect("PLE weight bindings on the seam");
            let ple_hist_stride = (ple_exact::PLE_HIST as u64) * (PLE_HN as u64) * 2;
            let ple_row = (PLE_HN as u64) * 2;
            if step.kernel == "ferrite_w97_ple_conv_inject_bf16_spec_batched" {
                let hist_row_el = (ple_exact::PLE_HIST as u64) * (PLE_HN as u64);
                let tok_per_seq = if ctx.spec_block > 0 {
                    ctx.spec_block as u64
                } else {
                    (t / ctx.n_seqs.max(1)).max(1) as u64
                };
                args.push(p(&scratch.ple_gv_bf16));
                args.push(p(&scratch.ple_gvn_bf16));
                args.push(ple.conv_w);
                args.push(p(&scratch.ple_conv_hist_bf16));
                args.push(ctx.spec.map_or(0u64, |s| s.ple_conv_pre));
                args.push(p(&scratch.hc_stream));
                args.push(ctx.control_dev);
                args.push(hist_row_el);
                args.push(tok_per_seq);
            } else if ctx.n_seqs > 1 {
                let hist_row_el = (ple_exact::PLE_HIST as u64) * (PLE_HN as u64);
                args.push(p(&scratch.ple_gv_bf16));
                args.push(p(&scratch.ple_gvn_bf16));
                args.push(ple.conv_w);
                args.push(p(&scratch.ple_conv_hist_bf16));
                args.push(p(&scratch.hc_stream));
                args.push(hist_row_el as u64);
            } else {
                // Wave 38B: multi-seq spec mode walks ONE sequence's
                // block (`seq = s * DF_BLOCK` rows, t_len = the block).
                args.push(p(&scratch.ple_gv_bf16) + seq * ple_row);
                args.push(p(&scratch.ple_gvn_bf16) + seq * ple_row);
                args.push(ple.conv_w);
                args.push(p(&scratch.ple_conv_hist_bf16) + state_seq * ple_hist_stride);
                args.push(p(&scratch.hc_stream) + seq * ple_row);
                args.push(if ctx.spec_block > 0 { ctx.spec_block } else { t as u32 });
            }
        }
        // Wave 32A: the exact-tape DFlash2 tap gather (spec tape only).
        // ferrite_dflash2_tap_gather(src_layer_bf16, dst_dfsrc_bf16, tap_idx,
        // n_taps, hidden_size, n_tokens): copies this step's `T` rows of
        // `hc_x_bf16` (the normed block input of layer tap+1 = the read
        // layer) into the tap column slice of `dfsrc_taps [T, n_taps, hidden]`.
        PlanPhase::DflashTapGather => {
            let read_layer = step.layer.expect("tap read layer");
            args.push(p(&scratch.hc_x_bf16)); // src_layer_bf16
            args.push(p(&scratch.dfsrc_taps)); // dst [T, n_taps, hidden]
            args.push(((read_layer - 20) / 4) as u32); // tap_idx 0..4
            args.push(ctx.cfg.dflash2_layers.max(1) as u32); // n_taps
            args.push(ctx.cfg.hidden_size as u32); // hidden_size
            args.push(t as u32); // n_tokens
        }
        other => panic!("exact tape: unhandled phase {other:?} with kernel {}", step.kernel),
    }
    // Wave 30A: every batched companion carries the trailing `t_total`
    // argument (the tape width the kernel clamps with
    // `t_cnt = min(8, t_total - blockIdx.y * 8)`); the single-token twins
    // have no such argument.
    if is_batched_dense_kernel(step.kernel) {
        args.push(t as u32);
    }
    args.count()
}

/// All 16 compiled `gfx1201` HSACO modules plus their resolved entry
/// points (67 names for the manifest).
///
/// The module guards keep every [`HipFunction`] handle valid. On a device
/// fault, [`device_sync_or_fault_stop`] marks the guards faulted and their
/// `Drop` skips `hipModuleUnload` (fail-stop teardown policy).
pub struct LoadedKernelTable {
    /// RAII module handles; order follows [`GFX1201_BUNDLES`].
    modules: Vec<HipModuleGuard>,
    /// Resolved entry points by manifest kernel name.
    functions: HashMap<&'static str, HipFunction>,
}

impl LoadedKernelTable {
    /// Load every bundle in [`GFX1201_BUNDLES`]. Errors when a bundle has
    /// no compiled HSACO path — rebuild `ferrite-kernels` with ROCm 10.1
    /// (`build.rs` degrades to a warning without a compiler, leaving the
    /// `option_env!` paths `None`).
    pub fn load(rt: &Arc<HipRuntime>) -> Result<Self, EngineError> {
        let mut modules: Vec<(&str, &[&'static str])> = Vec::with_capacity(GFX1201_BUNDLES.len());
        for bundle in GFX1201_BUNDLES {
            let path = bundle.hsaco_path.ok_or_else(|| {
                EngineError::Backend(format!(
                    "bundle {} has no compiled HSACO path; rebuild ferrite-kernels with ROCm 10.1",
                    bundle.bundle_name
                ))
            })?;
            modules.push((path, bundle.expected_kernels));
        }
        Self::load_from_paths(rt, &modules)
    }

    /// Load `(hsaco_path, kernel names)` pairs and resolve every listed
    /// entry point. The production route is [`LoadedKernelTable::load`] over
    /// the manifest; explicit paths are the CPU-test seam over the fake
    /// HIP shim.
    pub fn load_from_paths(
        rt: &Arc<HipRuntime>,
        modules: &[(&str, &[&'static str])],
    ) -> Result<Self, EngineError> {
        let mut table = Self {
            modules: Vec::with_capacity(modules.len()),
            functions: HashMap::new(),
        };
        for &(path, kernels) in modules {
            let c_path = CString::new(path)
                .map_err(|_| EngineError::Backend(format!("HSACO path has an interior NUL: {path}")))?;
            let module = HipModuleGuard::load(rt, &c_path)
                .map_err(|e| EngineError::Backend(format!("hipModuleLoad {path}: {e}")))?;
            for &name in kernels {
                let c_name = CString::new(name).map_err(|_| {
                    EngineError::Backend(format!("kernel name has an interior NUL: {name}"))
                })?;
                let func = module.get_function(&c_name).map_err(|e| {
                    EngineError::Backend(format!("hipModuleGetFunction {name} in {path}: {e}"))
                })?;
                table.functions.insert(name, func);
            }
            table.modules.push(module);
        }
        Ok(table)
    }

    /// The resolved entry point for one manifest kernel name.
    pub fn kernel(&self, name: &str) -> Result<&HipFunction, EngineError> {
        self.functions.get(name).ok_or_else(|| {
            EngineError::Backend(format!("kernel entry point not loaded: {name}"))
        })
    }

    /// Number of resolved entry points (67 for the gfx1201 manifest).
    pub fn len(&self) -> usize {
        self.functions.len()
    }

    /// `true` when no entry point resolved.
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    /// Loaded module handles (fail-stop bookkeeping / tests).
    pub fn modules(&self) -> &[HipModuleGuard] {
        &self.modules
    }

    /// Mutable loaded module handles (the fail-stop sync marks them).
    pub fn modules_mut(&mut self) -> &mut [HipModuleGuard] {
        &mut self.modules
    }
}

// ---------------------------------------------------------------------------
// Gfx1201LiveBackend
// ---------------------------------------------------------------------------

/// Fail-stop adapter over [`VramArena`]: the arena exposes
/// `mark_faulted`/`faulted` but does not implement the HAL [`FailStop`]
/// trait, and `ferrite-hal` is read-only in this slice.
struct ArenaFailStop<'a>(&'a mut VramArena);

impl FailStop for ArenaFailStop<'_> {
    fn mark_faulted(&mut self) {
        self.0.mark_faulted();
    }
    fn faulted(&self) -> bool {
        self.0.faulted()
    }
}

/// Wave 33A / 81 / 86 / 89: exact-trunk HIP Graph cache key — `(batch_tokens,
/// batch_seqs, seq_slot, spec, spec_anchor_mode, qsa_score_bucket,
/// include_tail, kv_only_last_layer, lm_topk_gpu, lm_head_screened)`.
pub type ExactGraphKey = (usize, usize, u32, bool, bool, u32, bool, bool, bool, bool);

/// Returns `true` when `key` is eligible for HIP graph capture or compiled HSA
/// AQL `PassTape` caching: either `spec_anchor_mode` is active (verify widths)
/// or `batch_tokens` is a standard power-of-two trunk width (`1..=2048`).
/// Non-standard one-off prefill remainders (e.g. `37`, `347`, `871`) execute
/// directly without allocating permanent graph executables or kernarg slabs.
const fn is_cacheable_trunk_width(key: &ExactGraphKey) -> bool {
    key.4
        || matches!(
            key.0,
            1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048
        )
}

fn touch_lru_map(lru: &mut HashMap<ExactGraphKey, u64>, tick: &mut u64, key: &ExactGraphKey) {
    *tick = tick.wrapping_add(1);
    lru.insert(*key, *tick);
}

fn insert_lru_cached<V>(
    map: &mut HashMap<ExactGraphKey, V>,
    lru: &mut HashMap<ExactGraphKey, u64>,
    tick: &mut u64,
    cap: usize,
    key: ExactGraphKey,
    val: V,
    mut before_evict: impl FnMut() -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    if !map.contains_key(&key) && map.len() >= cap {
        before_evict()?;
        while map.len() >= cap {
            let Some(victim) = map
                .keys()
                .copied()
                .min_by_key(|k| lru.get(k).copied().unwrap_or(0))
            else {
                break;
            };
            map.remove(&victim);
            lru.remove(&victim);
        }
    }
    map.insert(key, val);
    touch_lru_map(lru, tick, &key);
    Ok(())
}

/// Wave 92: recorded exact-trunk GPU step for direct HSA AQL `PassTape`
/// compilation and buffer-disjoint concurrent scheduling.
struct RecordedExactStep {
    kernel: &'static str,
    phase: PlanPhase,
    layer: Option<usize>,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    lds: usize,
    args: KernelArgs,
    barrier: bool,
}

fn is_qsa_indexer_kernel(kernel: &str) -> bool {
    matches!(
        kernel,
        "ferrite_qsa_qk_proj_bf16_wmma"
            | "ferrite_w83_qsa_qk_proj_bf16_wmma_t64"
            | "ferrite_qsa_index_bkey_update_bf16"
            | "ferrite_w97_qsa_index_bkey_update_paged_bf16"
            | "ferrite_qsa_index_qnorm_rope_bf16"
            | "ferrite_qsa_score_pages_bf16_wmma"
            | "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"
            | "ferrite_w92_qsa_score_pages_bf16_wmma_m64"
            | "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
            | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
            | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64"
            | "ferrite_qsa_select_top512"
            | "ferrite_w83_qsa_select_top512_local"
            | "ferrite_w83_qsa_select_top512_merge"
            | "ferrite_w84_qsa_select_top512_1024"
            | "ferrite_w92_qsa_select_chunk_top512"
            | "ferrite_w92_qsa_select_merge_top512"
            | "ferrite_w92_qsa_select_wide_sampled"
    )
}

fn kernel_args_to_explicit_vec(
    args: &mut KernelArgs,
    meta: &HsaKernelMeta,
    kernel_name: &str,
) -> Result<Vec<Vec<u8>>, RuntimeError> {
    let explicit_sizes: Vec<usize> = meta
        .args
        .iter()
        .filter(|a| a.hidden == HiddenArg::None)
        .map(|a| a.size as usize)
        .collect();
    if args.count() != explicit_sizes.len() {
        return Err(RuntimeError::Backend(format!(
            "AQL kernarg count mismatch for {kernel_name}: packed {} args, metadata expects {}",
            args.count(),
            explicit_sizes.len()
        )));
    }
    let ptrs = args.as_param_ptrs();
    let mut out = Vec::with_capacity(explicit_sizes.len());
    for (i, &sz) in explicit_sizes.iter().enumerate() {
        if sz == 0 || sz > 16 {
            return Err(RuntimeError::Backend(format!(
                "AQL unsupported explicit arg #{i} size {sz} for {kernel_name}"
            )));
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptrs[i].cast::<u8>(), sz) };
        out.push(bytes.to_vec());
    }
    Ok(out)
}

/// Wave 92: reorder buffer-disjoint exact-trunk launches and clear `barrier`
/// bits (`HSA_PACKET_HEADER_BARRIER = 0`) on concurrent followers:
/// 1. FFN (non-`pk_moe`): `[B=1] Router -> [B=0] ShexpGateUp -> ([B=1] BuildGrp) -> [B=1] MoeGateUp -> [B=0] ShexpDown -> [B=1] MoeGateUpFwq -> [B=1] MoeDown`
/// 2. GDN: `[B=1] GdnInProj` (or `[B=1] TapGather -> [B=0] GdnInProj`) -> `[B=0] GdnAbProj` -> `[B=1] GdnRecurrent/GdnConv`
/// 3. QSA: `[B=1] QsaQgProj -> [B=0] QsaKProj -> ([B=0] QsaVProj) -> ([B=0] qsa_qk_proj -> [B=1] bkey_update -> [bucket>0: B=1 qnorm_rope/score/select] -> [B=0] QkNormRopeKv)` -> `[B=1] QsaAttn`
/// 4. PLE: `Layer 0 HcWriteFfn [B=1] -> [B=0] PleQuant -> [B=1] PleKeyProj -> [B=0] PleValueProj -> [B=1] PleGate -> [B=1] PleConvInject`
fn apply_aql_concurrency(steps: &mut Vec<RecordedExactStep>) {
    let orig_len = steps.len();
    if orig_len == 0 {
        return;
    }

    // 4. PLE seam (Layer 0 write + Layer 1 PLE chain).
    for i in 0..steps.len().saturating_sub(5) {
        if steps[i].phase == PlanPhase::ExactHcWriteFfn
            && steps[i + 1].phase == PlanPhase::ExactPleQuant
            && steps[i + 2].phase == PlanPhase::ExactPleKeyProj
            && steps[i + 3].phase == PlanPhase::ExactPleValueProj
            && steps[i + 4].phase == PlanPhase::ExactPleGate
            && steps[i + 5].phase == PlanPhase::ExactPleConvInject
        {
            steps[i].barrier = true;
            steps[i + 1].barrier = false;
            steps[i + 2].barrier = true;
            steps[i + 3].barrier = false;
            steps[i + 4].barrier = true;
            steps[i + 5].barrier = true;
        }
    }

    // 2. GDN layers: TapGather / GdnInProj / GdnAbProj.
    for i in 0..steps.len() {
        if steps[i].phase == PlanPhase::ExactGdnAbProj
            && i > 0
            && steps[i - 1].phase == PlanPhase::ExactGdnInProj
            && steps[i - 1].layer == steps[i].layer
        {
            if i >= 2
                && steps[i - 2].phase == PlanPhase::DflashTapGather
                && steps[i - 2].layer == steps[i - 1].layer
            {
                steps[i - 2].barrier = true;
                steps[i - 1].barrier = false;
            }
            steps[i].barrier = false;
        }
    }

    // 3. QSA layers & 1. FFN layers (span-level reordering).
    let mut out = Vec::with_capacity(orig_len);
    let mut iter = steps.drain(..).peekable();
    while let Some(step) = iter.next() {
        if step.phase == PlanPhase::ExactQsaQgProj {
            let layer = step.layer;
            let mut span = vec![step];
            while let Some(next) = iter.peek() {
                if next.layer == layer
                    && matches!(
                        next.phase,
                        PlanPhase::ExactQsaQgProj
                            | PlanPhase::ExactQsaKProj
                            | PlanPhase::ExactQsaVProj
                            | PlanPhase::ExactQsaQkNormRopeKv
                            | PlanPhase::ExactQsaAttn
                    )
                {
                    span.push(iter.next().unwrap());
                } else {
                    break;
                }
            }
            let mut qg = Vec::new();
            let mut kv = Vec::new();
            let mut qk_proj = Vec::new();
            let mut bkey = Vec::new();
            let mut idx_sel = Vec::new();
            let mut qknorm = Vec::new();
            let mut attn = Vec::new();
            for mut s in span {
                s.barrier = true;
                match s.phase {
                    PlanPhase::ExactQsaQgProj => qg.push(s),
                    PlanPhase::ExactQsaKProj | PlanPhase::ExactQsaVProj => {
                        s.barrier = false;
                        kv.push(s);
                    }
                    PlanPhase::ExactQsaQkNormRopeKv => qknorm.push(s),
                    PlanPhase::ExactQsaAttn => {
                        if matches!(
                            s.kernel,
                            "ferrite_qsa_qk_proj_bf16_wmma" | "ferrite_w83_qsa_qk_proj_bf16_wmma_t64"
                        ) {
                            s.barrier = false;
                            qk_proj.push(s);
                        } else if matches!(
                            s.kernel,
                            "ferrite_qsa_index_bkey_update_bf16"
                                | "ferrite_w97_qsa_index_bkey_update_paged_bf16"
                        ) {
                            bkey.push(s);
                        } else if is_qsa_indexer_kernel(s.kernel) {
                            idx_sel.push(s);
                        } else {
                            attn.push(s);
                        }
                    }
                    _ => attn.push(s),
                }
            }
            out.extend(qg);
            out.extend(kv);
            if !qk_proj.is_empty() || !bkey.is_empty() || !idx_sel.is_empty() {
                for s in &mut qknorm {
                    s.barrier = false;
                }
                out.extend(qk_proj);
                out.extend(bkey);
                out.extend(idx_sel);
                out.extend(qknorm);
                out.extend(attn);
            } else {
                out.extend(qknorm);
                out.extend(attn);
            }
        } else if step.phase == PlanPhase::ExactRouter {
            let layer = step.layer;
            let mut span = vec![step];
            while let Some(next) = iter.peek() {
                if next.layer == layer
                    && matches!(
                        next.phase,
                        PlanPhase::ExactRouter
                            | PlanPhase::ExactMoeBuildGroups
                            | PlanPhase::ExactMoeGateUp
                            | PlanPhase::ExactMoeGateUpFwq
                            | PlanPhase::ExactMoeDown
                            | PlanPhase::ExactShexpGate
                            | PlanPhase::ExactShexpGateUp
                            | PlanPhase::ExactShexpDown
                    )
                {
                    span.push(iter.next().unwrap());
                } else {
                    break;
                }
            }
            let has_pk_moe = span.iter().any(|s| {
                matches!(
                    s.kernel,
                    "ferrite_pk_moe_u4_t8" | "ferrite_pk_moe_u4_t8_pf" | "ferrite_w92_pk_moe_u4_lowt"
                )
            });
            if has_pk_moe {
                for mut s in span {
                    s.barrier = true;
                    out.push(s);
                }
                continue;
            }
            let mut router = Vec::new();
            let mut build_grp = Vec::new();
            let mut moe_gu = Vec::new();
            let mut moe_fwq = Vec::new();
            let mut moe_dn = Vec::new();
            let mut shexp_gate = Vec::new();
            let mut shexp_gu = Vec::new();
            let mut shexp_dn = Vec::new();
            for mut s in span {
                s.barrier = true;
                match s.phase {
                    PlanPhase::ExactRouter => router.push(s),
                    PlanPhase::ExactMoeBuildGroups => build_grp.push(s),
                    PlanPhase::ExactMoeGateUp => moe_gu.push(s),
                    PlanPhase::ExactMoeGateUpFwq => moe_fwq.push(s),
                    PlanPhase::ExactMoeDown => moe_dn.push(s),
                    PlanPhase::ExactShexpGate => shexp_gate.push(s),
                    PlanPhase::ExactShexpGateUp => shexp_gu.push(s),
                    PlanPhase::ExactShexpDown => shexp_dn.push(s),
                    _ => router.push(s),
                }
            }
            out.extend(router);
            if shexp_gate.is_empty() {
                for s in &mut shexp_gu {
                    s.barrier = false;
                }
                out.extend(shexp_gu);
            } else {
                for s in &mut shexp_gate {
                    s.barrier = false;
                }
                out.extend(shexp_gate);
                out.extend(shexp_gu);
            }
            out.extend(build_grp);
            out.extend(moe_gu);
            for s in &mut shexp_dn {
                s.barrier = false;
            }
            out.extend(shexp_dn);
            out.extend(moe_fwq);
            out.extend(moe_dn);
        } else {
            out.push(step);
        }
    }
    drop(iter);
    if let Some(first) = out.first_mut() {
        first.barrier = true;
    }
    if let Some(last) = out.last_mut() {
        last.barrier = true;
    }
    debug_assert_eq!(out.len(), orig_len);
    *steps = out;
}

/// Configurable AQL PassTape wait timeout (`FERRITE_AQL_TIMEOUT_SECS`, default
/// 30s, clamped 5..=300s). Tolerates transient KFD queue eviction/restore
/// pauses on shared-GPU hosts without prematurely abandoning in-flight packets.
fn aql_submit_timeout_ns() -> u64 {
    let secs = std::env::var("FERRITE_AQL_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(30)
        .clamp(5, 300);
    secs.saturating_mul(1_000_000_000)
}

/// Target for `emit_exact_steps`: either live HIP stream launches or AQL step recording.
enum ExactEmitTarget<'a> {
    HipStream(&'a LoadedKernelTable),
    AqlRecord(&'a mut Vec<RecordedExactStep>),
}

/// Wave 92: live direct-HSA AQL state for compiling and submitting whole-trunk
/// [`OwnedAqlPassTape`]s without HIP graph overhead (`FERRITE_AQL_TAPE=1`).
struct AqlTrunkState {
    // Field drop order is significant: tapes -> dispatcher -> executables -> rt.
    tapes: HashMap<ExactGraphKey, OwnedAqlPassTape>,
    tape_lru: HashMap<ExactGraphKey, u64>,
    lru_tick: u64,
    max_tapes: usize,
    dispatcher: OwnedAqlTapeDispatcher,
    _executables: Vec<OwnedHsaExecutable>,
    kernel_table: HashMap<String, (HsaKernelDescriptor, HsaKernelMeta)>,
    rt: Arc<HsaRuntime>,
    agent: HsaAgent,
    faulted: Arc<AtomicBool>,
    kernarg_pool: HsaMemoryPool,
    kernarg_align: usize,
    hdp_flush: *mut u32,
}

// SAFETY: AqlTrunkState is owned exclusively by Gfx1201LiveBackend; `hdp_flush`
// is a static BAR MMIO address valid while `rt` lives.
unsafe impl Send for AqlTrunkState {}

impl AqlTrunkState {
    fn init() -> Result<Self, RuntimeError> {
        let rt = Arc::new(HsaRuntime::load()?);
        let agent = rt.select_gfx1201_agent()?;
        let faulted = Arc::new(AtomicBool::new(false));
        let mut executables = Vec::with_capacity(GFX1201_BUNDLES.len());
        let mut kernel_table = HashMap::new();

        // ROCr invariant: load & freeze ALL executables BEFORE creating any HSA queue.
        for bundle in GFX1201_BUNDLES {
            let path = bundle.hsaco_path.ok_or_else(|| {
                RuntimeError::Backend(format!(
                    "bundle {} has no compiled HSACO path for AQL PassTape",
                    bundle.bundle_name
                ))
            })?;
            let hsaco = std::fs::read(path).map_err(|e| {
                RuntimeError::Backend(format!("read HSACO {path} for AQL PassTape: {e}"))
            })?;
            let elf = extract_gfx1201_code_object(&hsaco)?;
            let metas = parse_code_object_kernels(elf)?;
            let mut meta_by_name: HashMap<String, HsaKernelMeta> =
                HashMap::with_capacity(metas.len() * 2);
            for meta in metas {
                let base = meta.symbol.trim_end_matches(".kd").to_owned();
                meta_by_name.insert(base, meta);
            }
            let exe = OwnedHsaExecutable::load(rt.clone(), agent, &hsaco, faulted.clone())?;
            for &name in bundle.expected_kernels {
                let desc = exe.resolve_kernel(name)?;
                let meta = meta_by_name
                    .remove(name)
                    .ok_or_else(|| {
                        RuntimeError::Backend(format!(
                            "AQL metadata missing kernel {name} in {path}"
                        ))
                    })?;
                kernel_table.insert(name.to_owned(), (desc, meta));
            }
            executables.push(exe);
        }

        let (kernarg_pool, kernarg_align, hdp_flush) = match rt.select_kernarg_pool(agent) {
            Ok((pool, align)) => {
                let probe_bytes = align.max(64);
                let probe_ok = rt.pool_allocate(pool, probe_bytes).and_then(|ptr| {
                    let res = if !rt.pool_accessible_by_all(pool)? {
                        let mut grant = vec![agent];
                        grant.extend(rt.cpu_agents()?);
                        rt.agents_allow_access(&grant, ptr)
                    } else {
                        Ok(())
                    };
                    let _ = rt.pool_free(ptr);
                    res
                });
                if probe_ok.is_ok() {
                    let hdp = rt.agent_hdp_flush(agent).unwrap_or(std::ptr::null_mut());
                    (pool, align, hdp)
                } else {
                    let (host_pool, host_align) = rt.select_host_fine_pool()?;
                    (host_pool, host_align, std::ptr::null_mut())
                }
            }
            Err(_) => {
                let (host_pool, host_align) = rt.select_host_fine_pool()?;
                (host_pool, host_align, std::ptr::null_mut())
            }
        };

        let dispatcher = OwnedAqlTapeDispatcher::new(rt.clone(), agent, faulted.clone())?;
        Ok(Self {
            tapes: HashMap::new(),
            tape_lru: HashMap::new(),
            lru_tick: 0,
            max_tapes: env_usize_default("FERRITE_MAX_AQL_TAPES", DEFAULT_MAX_AQL_TAPES),
            dispatcher,
            _executables: executables,
            kernel_table,
            rt,
            agent,
            faulted,
            kernarg_pool,
            kernarg_align,
            hdp_flush,
        })
    }

    fn compile_tape(&self, recorded: &mut [RecordedExactStep]) -> Result<OwnedAqlPassTape, RuntimeError> {
        let mut compiled = Vec::with_capacity(recorded.len());
        for step in recorded.iter_mut() {
            let (desc, meta) = self.kernel_table.get(step.kernel).ok_or_else(|| {
                RuntimeError::Backend(format!("AQL kernel table missing {}", step.kernel))
            })?;
            let explicit_args = kernel_args_to_explicit_vec(&mut step.args, meta, step.kernel)?;
            compiled.push(AqlCompiledStep {
                kernel_object: desc.kernel_object,
                meta,
                explicit_args,
                grid: step.grid,
                block: step.block,
                dynamic_lds: step.lds as u32,
                barrier: step.barrier,
            });
        }
        let tape = OwnedAqlPassTape::compile(
            self.rt.clone(),
            self.agent,
            self.kernarg_pool,
            self.kernarg_align,
            self.hdp_flush,
            &compiled,
            self.faulted.clone(),
        )?;
        Ok(tape)
    }
}

/// Live `gfx1201` backend: the real [`ExecutionBackend`] over the frozen
/// VRAM arena, the resolved kernel table and one HIP stream.
///
/// Startup contract ([`Gfx1201LiveBackend::new`]): select the `gfx1201`
/// device, `hipMalloc` the arena, carve the control slot + PLE injection
/// slice + sampled-token readback slice, then freeze the arena and the
/// runtime [`AllocationCounters`](ferrite_hal::hip_ffi::AllocationCounters).
/// Steady state (`upload_weights` + `execute_step`) then does `0`
/// `hipMalloc`.
///
/// Wave 5 Slice B adds two optional startup pieces
/// ([`Gfx1201LiveBackend::new_with_bindings`]): the transient activation
/// scratch ([`ActivationScratchLayout`], carved before the freeze) and the
/// resolved weight bindings ([`ModelWeightBindings`], exact VRAM addresses
/// over the upload plan). With both present, every dispatched
/// [`KernelStep`] packs per-phase real device pointers into its
/// [`KernelArgs`] instead of the Slice-A placeholder quad.
pub struct Gfx1201LiveBackend {
    rt: Arc<HipRuntime>,
    stream: HipStreamGuard,
    /// Wave 69A: reusable auxiliary stream for `hipGraph` fork/join
    /// branches (`shexp` vs `router+MoE`, `attn_k+v` vs `attn_qg`) and
    /// async `restore_spec_state_seqs` overlap. Created on exact backends
    /// when HIP event ops are resolved.
    aux_stream: Option<HipStreamGuard>,
    /// Wave 69A: disable-timing event recording the fork point on `stream`.
    fork_event: Option<HipEventGuard>,
    /// Wave 69A: disable-timing event recording the join point on `aux_stream`.
    join_event: Option<HipEventGuard>,
    /// Wave 90B: distinct per-layer `hipEvent_t` pool (64 pairs) for
    /// multi-stream `hipGraph` fork/join so ROCm 10.1 never reuses the
    /// same event pair 50 times inside one captured graph.
    fork_events: Vec<HipEventGuard>,
    join_events: Vec<HipEventGuard>,
    /// Wave 69A: disable-timing event marking async spec-restore completion
    /// on `aux_stream`.
    restore_done_event: Option<HipEventGuard>,
    /// Wave 69A: true while `aux_stream` holds an unwaited `restore_spec_state_seqs`.
    restore_pending: AtomicBool,
    /// Wave 92: disable-timing event signaling Layer-36 tap gather completion
    /// on `self.stream` for overlapped DFlash2 `ingest_fc_kv_async` on `aux_stream`.
    tap_ready_event: Option<HipEventGuard>,
    /// Wave 92: disable-timing event signaling `ingest_fc_kv_async` completion
    /// on `aux_stream`.
    ingest_done_event: Option<HipEventGuard>,
    /// Frozen after startup: every steady-state carve and `hipMalloc`
    /// fails with [`HalError::SteadyStateAlloc`](ferrite_hal::HalError::SteadyStateAlloc).
    arena: VramArena,
    /// Arena capacity in bytes (Wave 17 Slice B: the repacked upload path
    /// bounds its device streams against it; `VramArena` exposes no
    /// capacity accessor and `ferrite-hal` is read-only).
    arena_capacity: usize,
    /// Wave 17 Slice B: byte offset inside the arena where the repacked
    /// weight streams live. The with-`.rad` route carves a weight region
    /// past the activation scratch (so the upload can never stomp the live
    /// planes) and resolves its bindings with `base + weight_region` as
    /// the VRAM base; the plan-only route keeps 0 (unchanged Wave 5-16
    /// behaviour).
    weight_region: u64,
    kernels: LoadedKernelTable,
    /// Host-side staging value of the 64 B control block (one async H2D
    /// per step, ADR 0002 — never a spin-poll mailbox across OCuLink).
    control_host: StepControlSlot,
    /// Pinned 64 B staging mirror for `control_host` on exact steps.
    control_pin: PinnedHost,
    /// Frozen-arena slice the control block lands in.
    control_dev: VramSlice,
    /// Frozen-arena slice the PLE injection vector lands in.
    ple_dev: VramSlice,
    /// Frozen-arena slice the sampled token IDs land in (D2H readback).
    samples_dev: VramSlice,
    /// Host readback buffer for the sampled token IDs.
    samples_host: Vec<u32>,
    /// Wave 9 Slice C: pre-allocated pinned host readback buffer for the LM head
    /// stage-2 partial logits (`max_batch * n_chunks` f32). Allocated once
    /// at startup, never in steady state. Wrapped in `UnsafeCell` so
    /// [`lm_head_topk_from_last_step`] can lazily populate it when
    /// `lm_argmax_gpu` only read back the 4 B/tok winners.
    host_partial_logits: UnsafeCell<PinnedHost>,
    /// Wave 9 Slice C: pre-allocated pinned host readback buffer for the LM head
    /// stage-2 partial argmax ids (`max_batch * n_chunks` i32).
    host_partial_ids: UnsafeCell<PinnedHost>,
    /// Wave 87: pre-allocated pinned host readback buffer for on-GPU greedy
    /// LM-head argmax logits (`max_batch` f32).
    host_argmax_logits: PinnedHost,
    /// Wave 87: pre-allocated pinned host readback buffer for on-GPU greedy
    /// LM-head argmax token ids (`max_batch` i32).
    host_argmax_ids: PinnedHost,
    /// Wave 88 / Wave 97: pre-allocated pinned host readback buffer for on-GPU
    /// top-64 LM-head logits (`32 * 64` f32 = 8192 B, covering `C=4 x block_len=8`).
    host_topk_logits: PinnedHost,
    /// Wave 88 / Wave 97: pre-allocated pinned host readback buffer for on-GPU
    /// top-64 LM-head token ids (`32 * 64` i32 = 8192 B).
    host_topk_ids: PinnedHost,
    /// Wave 87: `true` when `host_partial_{logits,ids}` already hold the last
    /// step's stage-1 partials; `false` when `lm_argmax_gpu` skipped the
    /// 496 KiB partial D2H (lazy-populated by `lm_head_topk_from_last_step`).
    host_partials_synced: Cell<bool>,
    /// Wave 88 / Wave 97: `true` when `host_topk_{logits,ids}` already hold the
    /// last step's top-64 sorted candidates (`k <= 64`, `batch_tokens <= 32`).
    host_topk_synced: Cell<bool>,
    /// Wave 87: batch width `T` of the most recent LM head execution.
    last_lm_batch_t: usize,
    /// Wave 9 Slice C: pre-allocated H2D staging for the token embeddings
    /// (`max_batch * hc_count * hidden_size` BF16 words): branch 0 carries
    /// the embedding row, branches 1..hc_count are zeroed to match the
    /// Qwen4 Hyper-Connections initialization. Wave 58A D1: PINNED
    /// (hipHostAlloc) — the async H2D enqueues without a pageable bounce.
    host_embed_staging: PinnedHost,
    /// Pre-allocated pinned QSA plane staging (`positions`, `slot_to_page`,
    /// `num_sel_pages`, `selected_pages`).
    host_qsa_staging: PinnedHost,
    /// Wave 83: lazily allocated pinned D2H staging (~61.6 MiB) for
    /// [`save_recurrent_checkpoint`] so checkpoints avoid pageable OCuLink
    /// bounce buffers and pre-D2H zero-faulting.
    host_ckpt_staging: Option<PinnedHost>,
    /// Wave 18: pre-allocated zero buffer for the `moe_accum_f32` plane
    /// (`max_batch * 2048 * 4` bytes). `execute_step` H2D-copies the
    /// needed prefix before every `MoeDown` dispatch so the kernel's
    /// `atomicAdd` starts at a clean `0.0f` with 0 steady-state heap
    /// allocations.
    host_moe_accum_zeros: Vec<u8>,
    /// Row capacity of the pre-allocated Wave 9 host buffers.
    max_batch: usize,
    /// Wave 24B: the model config snapshot (the exact runner builds its
    /// tapes and packs its arguments from this; the compact paths use the
    /// pinned config).
    cfg_snapshot: Qwen4ModelConfig,
    /// Stage-2 partial chunks per token (`vocab_size.div_ceil(32)`).
    n_chunks: usize,
    /// Pinned vocab size for the stage-2 reducer.
    vocab_size: u32,
    /// Hyper-Connection branch count (embedding staging row geometry).
    hc_count: usize,
    /// Model hidden size (embedding staging row geometry).
    hidden_size: usize,
    /// Wave 20: GDN K-head count passed to the recurrent kernel (the
    /// `[T, 16, 256]` q/k segment geometry of `qkv_bf16`).
    gdn_n_k_heads: u32,
    /// Wave 20: GDN V-head count launched with the recurrent kernel —
    /// always exactly the V-head capacity of the carved
    /// `gdn_state_ping` / `gdn_state_pong` planes (`max(cfg.n_v_heads,
    /// GDN_STATE_MIN_HEADS)`), never a hardcoded constant.
    gdn_n_v_heads: u32,
    /// Transient activation planes carved at startup (Wave 5 Slice B).
    /// `None` keeps the Slice-A dispatch (placeholder kernel args).
    scratch: Option<ActivationScratchLayout>,
    /// Wave 24B: the exact-trunk planes ([`ExactScratchLayout`]), carved
    /// before the freeze by [`Gfx1201LiveBackend::new_with_bindings_exact`].
    /// `None` keeps the compact-tape dispatch.
    exact_scratch: Option<ExactScratchLayout>,
    /// Wave 32A: the speculative rollback snapshot planes (`Some` after
    /// [`enable_dflash2_spec`](Self::enable_dflash2_spec): the exact trunk
    /// then runs the tap-gather + state-snapshot spec tape). `spec_buf`
    /// owns the backing device allocation (setup-time `hipMalloc`).
    spec: Option<SpecSnapshots>,
    spec_buf: Option<VramBuffer>,
    /// Wave 41C: `true` (the default) runs the Wave 40A anchor-replay spec
    /// tape (the spec recurrent writes ZERO state; `restore_spec_state`
    /// commits it). `false` switches the spec dispatch to the Wave 41C
    /// PREFILL-CAPTURE tape: the 5 DFlash2 tap gathers stay, every GDN
    /// phase routes the plain IN-PLACE kernels, and the packer sees no
    /// snapshot planes — so prefill chunks commit `gdn_state_all` /
    /// `gdn_conv_state_all` directly without any restore call.
    spec_anchor_mode: bool,
    /// Wave 40A debug seam: (conv, recurrent, qknorm, attn) launch counts
    /// accumulated over the multi-seq spec dispatches.
    spec_launch_counts: (u32, u32, u32, u32),
    /// Wave 24B: pre-allocated host PLE seam buffers — the Stage-0
    /// hc_stream D2H target and the PLE injection add scratch
    /// (`max_batch * hc * hidden` f32 each; zero steady-state allocs).
    host_hc_q: Vec<f32>,
    /// Wave 24B: pre-allocated host buffer for the PLE step output
    /// (`max_batch * hc * hidden` f32).
    host_hc_out: Vec<f32>,
    /// Wave 27A: pre-allocated pinned host staging for the GPU PLE seam's
    /// gathered n-gram rows (`max_batch * 2048` BF16 words; the gather writes
    /// here, one tiny async H2D copies them — zero steady-state allocs).
    host_ple_e: PinnedHost,
    /// Wave 68A: when `true`, the caller has already prefaulted the PLE table
    /// at startup, so `execute_exact_trunk_step_positions` skips per-step
    /// `MADV_WILLNEED` bursts.
    ple_prefaulted: bool,
    /// Resolved per-layer weight bindings over the upload plan
    /// (Wave 5 Slice B). `None` keeps the Slice-A dispatch.
    bindings: Option<ModelWeightBindings>,
    /// Recorded one-step AQL tapes keyed by `batch_t` (tokens per step).
    /// A repeated batch geometry reuses its tape instead of re-recording.
    /// `kernarg_address` stays 0 until the live queue consumer lands (the
    /// ghost consumer of the root `CONTEXT.md` owns the kernarg staging).
    tapes: HashMap<usize, AqlTape>,
    /// Steady-state dispatch mode (Wave 8 Slice B): [`AqlDispatchMode`]
    /// selects HIP stream launches vs AQL ring replay of the recorded tape.
    mode: AqlDispatchMode,
    /// Exact packet count of the recorded tape, re-tracked on every
    /// steady-state step (Wave 8 Slice B replay hook).
    tape_packet_count: usize,
    /// Successful [`Gfx1201LiveBackend::replay_tape_into_ring`] calls
    /// (Wave 8 Slice B steady-state replay counter).
    aql_tape_replays: u64,
    /// Wave 15 Slice A: instantiated HIP Graph executables keyed by
    /// `batch_t` — the captured 208-launch decode chain, replayed with
    /// ONE `hipGraphLaunch` per steady-state step. Empty while
    /// `hip_graph_enabled` is false (the Wave 4 direct-launch path).
    hip_graphs: HashMap<usize, HipGraphExecGuard>,
    /// Wave 15 Slice A: capture/replay policy knob (off = per-step
    /// `hipModuleLaunchKernel` launches, the Wave 4 contract).
    hip_graph_enabled: bool,
    /// Successful `hipGraphLaunch` replays of the cached graphs
    /// (Wave 15 Slice A steady-state replay counter).
    hip_graph_replays: u64,
    /// Wave 32B: instantiated EXACT-trunk HIP Graph executables keyed by
    /// [`ExactGraphKey`] — captured on the SECOND call per key (Wave 33A:
    /// deferred capture keeps one-shot prefill chunks off the ~47 ms
    /// capture path). Wave 53A D1: ONE whole-trunk graph per key — Layer 0
    /// + the five GPU PLE launches + Layers 1..39 + tail in a single
    /// executable captured with ONE begin/end pair, replayed with ONE
    /// `hipGraphLaunch` and ZERO mid-step host work: the GPU-seam PLE
    /// gather + `ple_e_bf16` H2D run BEFORE the launch (the gather is a
    /// pure function of the token-id window, which the host knows before
    /// Layer 0). Every dynamic per-step input (embeddings, control block,
    /// QSA planes, PLE rows) crosses H2D OUTSIDE the graph, so the replay
    /// reads the updated VRAM values. `PleSeam::Cpu` never captures (its
    /// D2H/step/H2D seam reshapes Stage 1 and stays between the stages);
    /// `FERRITE_NO_HIP_GRAPH=1` opts out entirely.
    exact_graphs: HashMap<ExactGraphKey, HipGraphExecGuard>,
    exact_graph_lru: HashMap<ExactGraphKey, u64>,
    /// Wave 33A: per-key call counter gating the deferred capture — a
    /// key captures on its SECOND call, so one-shot chain-prefill chunks
    /// (seen once per key) never pay the capture penalty.
    exact_graph_seen: HashMap<ExactGraphKey, u32>,
    /// Wave 32B: exact-trunk capture/replay policy (default ON for the
    /// exact decode; the `FERRITE_NO_HIP_GRAPH=1` env var or
    /// [`set_exact_hip_graph`](Self::set_exact_hip_graph) opts out).
    exact_hip_graph: bool,
    /// Wave 88: allow exact-trunk HIP graph capture/replay for wide prefill
    /// chunks (`batch_tokens >= 256`, default OFF; `FERRITE_WIDE_HIP_GRAPH=1` enables).
    wide_hip_graph: bool,
    /// Successful exact-trunk `hipGraphLaunch` replays
    /// (Wave 32B steady-state replay counter).
    exact_hip_graph_replays: u64,
    /// Wave 92: cached split-graph pairs (`(graph_pre_tap36, graph_post_tap36)`)
    /// for overlapped DFlash2 `ingest_fc_kv_async` (`FERRITE_SPEC_INGEST_OVERLAP=1`).
    exact_split_graphs: HashMap<ExactGraphKey, (HipGraphExecGuard, HipGraphExecGuard)>,
    exact_split_graph_lru: HashMap<ExactGraphKey, u64>,
    graph_lru_tick: u64,
    max_exact_graphs: usize,
    max_exact_split_graphs: usize,
    /// Wave 92: opt-in speculative `ingest_fc_kv_async` overlap toggle.
    spec_ingest_overlap: bool,
    /// Wave 92: cached existence of `ferrite_w86_hc_enter_broadcast_bf16`.
    has_hc_enter_bcast: bool,
    /// Wave 92: prestaged `(positions, step_ctrl, queue_h2d)` tuple to skip
    /// redundant `qsa_upload_planes` & `push_exact_control` in steady state.
    prestaged_qsa_ctrl: Option<(Vec<u32>, StepControlSlot, bool)>,
    /// Wave 92 / Wave 97: backend state snapshot matching `prestaged_qsa_ctrl`
    /// (`(batch_seqs, active_slots, gdn_src_slots, spec_on, spec_anchor_mode, zero_copy_gdn_restore, steps)`).
    prestaged_ctrl_snapshot: Option<(usize, [u32; 4], [i32; 4], bool, bool, bool, u64)>,
    /// Wave 92: direct HSA AQL `OwnedAqlPassTape` dispatch toggle (`FERRITE_AQL_TAPE=1`).
    aql_tape_enabled: bool,
    /// Wave 92: buffer-disjoint concurrent AQL packet scheduling toggle (`FERRITE_AQL_CONCURRENT != "0"`).
    aql_concurrent: bool,
    /// Wave 92: prevents repeated lazy AQL init retries if HSA/AQL init fails.
    aql_init_failed: bool,
    /// Wave 92: lazy HSA AQL state (`OwnedAqlPassTape` cache + dispatcher).
    aql_state: Option<AqlTrunkState>,
    /// Wave 92: successful direct HSA AQL `OwnedAqlPassTape` submissions.
    exact_aql_tape_replays: u64,
    /// Wave 92: 180K QSA indexer opt-in (`FERRITE_W92_QSA_IDX=1`).
    w92_qsa_idx: bool,
    /// Wave 92: QSA USEL union-table prefill opt-in (`FERRITE_W92_QSA_USEL=1`).
    w92_qsa_usel: bool,
    /// Wave 92: low-T persistent MoE opt-in (`FERRITE_W92_PK_MOE_LOWT=1`).
    w92_pk_moe_lowt: bool,
    /// Wave 92: MoE dotrun prefetch opt-in (`FERRITE_W92_MOE_PREFETCH=1`).
    w92_moe_prefetch: bool,
    /// Wave 58A D1: the speculative-rollback restore state (ctrl slot +
    /// pinned staging + captured graphs + counters). `None` before
    /// [`enable_dflash2_spec`](Self::enable_dflash2_spec).
    spec_restore: Option<SpecRestoreState>,
    /// Wave 58A D1: the spec-restore graph policy (the
    /// `FERRITE_NO_SPEC_GRAPH=1` env var or
    /// [`set_spec_restore_graph`](Self::set_spec_restore_graph) opts out).
    spec_restore_graph: bool,
    /// Wave 70A: zero-copy GDN snapshot restore — skip copying 60/240 MiB
    /// `gdn_state_snaps -> gdn_state_all` on partial accept and instead pass
    /// the committed snapshot slot (`slot + 1`, or `0` for live) in
    /// `StepControlSlot::reserved[0..4]`.
    zero_copy_gdn_restore: bool,
    /// Wave 70A: per-sequence source slot for the next spec verify step
    /// (`-1` = read from live `gdn_state_all`; `k >= 0` = read directly from
    /// `gdn_state_snaps[seq][k]`).
    gdn_src_slots: [i32; 4],
    /// Wave 69A: multi-stream `hipGraph` fork/join policy (`FERRITE_GRAPH_FORK=0`
    /// disables).
    graph_fork: bool,
    /// Wave 69A: async spec-restore overlap onto `aux_stream`
    /// (`FERRITE_RESTORE_OVERLAP=0` disables).
    restore_overlap: bool,
    /// Wave 75D: non-blocking `gfx1201` L2/MALL weight prefetching
    /// (`FERRITE_MALL_PREFETCH=1`).
    mall_prefetch: bool,
    /// Wave 75D: persistent single-launch MoE tail (`FERRITE_PK_MOE=1`).
    pk_moe: bool,
    /// Wave 79C: 4-wave split-KV exact QSA attention (`FERRITE_QSA_SPLITKV4=1`).
    qsa_splitkv4: bool,
    /// Wave 81: GQA-8 shared-KV exact causal QSA attention for `T >= 64` prefill (`FERRITE_QSA_GQA8=0` disables).
    qsa_gqa8: bool,
    /// Wave 81 Phase 2: 4-wave BF16-WMMA GQA-8 exact causal QSA attention (`FERRITE_QSA_WMMA=0` disables).
    qsa_wmma: bool,
    /// Wave 81 Phase 3: zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair kernel (`FERRITE_QSA_PAIR=0` disables).
    qsa_pair: bool,
    /// Wave 83: split-KV zero-LDS BQ=2 QSA pair decode (`FERRITE_QSA_PAIR_SPLITKV=0` disables).
    qsa_pair_splitkv: bool,
    /// Wave 83: split-block 8-chunk QSA top-512 select (`FERRITE_QSA_SPLIT_SEL=1` enables).
    qsa_split_sel: bool,
    /// Wave 84: 1024-thread LDS-cached QSA top-512 select (`FERRITE_QSA_SELECT_1024=0` disables).
    qsa_select_1024: bool,
    /// Wave 84: PF2/PF3 HC prefill pipeline (`FERRITE_HC_PF2=0` disables).
    hc_pf2: bool,
    /// Wave 84: Split-bf16 MoE + atomic-down + combined-buffer HC write (`FERRITE_MOE_W84=0` disables).
    moe_w84: bool,
    /// Wave 87: OutNorm elimination for wide-prefill HC (`FERRITE_HC_NONORM=0` disables).
    hc_nonorm: bool,
    /// Wave 87: On-GPU stage-2 greedy LM-head argmax fold (`FERRITE_LM_ARGMAX_GPU=0` disables).
    lm_argmax_gpu: bool,
    /// Wave 88: On-GPU stage-2 top-64 + argmax fold (`FERRITE_LM_TOPK_GPU=0` disables).
    lm_topk_gpu: bool,
    /// Wave 89: Two-stage screened nibble-plane LM head (`FERRITE_LM_HEAD_SCREENED=1` enables).
    lm_head_screened: bool,
    /// Wave 88: LDS-staged Q-fragment QSA pair attention (`FERRITE_W88_QSA_LDS=0` disables).
    w88_qsa_lds: bool,
    /// Wave 80: real QSA top-512 block indexer (`FERRITE_QSA_INDEXER`).
    qsa_indexer: bool,
    /// Wave 80: current bucketed QSA score width (0 when `max_pos < 2048` or
    /// indexer off; else `ceil(max_complete / 1024) * 1024`).
    qsa_score_bucket: u32,
    /// Wave 91A: number of leading rows (`0..qsa_sel_identity_rows`) in
    /// `exact.qsa_selected_pages` that currently hold the identity pattern
    /// `[0..512]`. Reset to `0` whenever `qsa_score_bucket > 0` (GPU
    /// `select_top512`) or long-context non-indexer sink+recent writes
    /// overwrite `exact.qsa_selected_pages`.
    qsa_sel_identity_rows: usize,
    /// Wave 91A: reusable positions scratch buffer for `start_pos`-based exact
    /// trunk wrappers (eliminates per-step `Vec<u32>` alloc + duplicate
    /// `qsa_upload_planes`).
    host_positions_scratch: Vec<u32>,
    /// Wave 75E A: async GDN commit overlap — forces the commit/restore onto
    /// the ONE `aux_stream` side stream and rotates the pinned staging + ctrl
    /// slot across two alternating buffers (`FERRITE_ASYNC_GDN_COMMIT=1` enables,
    /// default off for clean A/B).
    async_gdn_commit: bool,
    /// Wave 75E B: streamlined GDN middle — skips the provably-unread pre-step
    /// PLE snapshot on T=1 spec verifies (`FERRITE_GDN_FAST_MID=1` enables,
    /// default off).
    gdn_fast_mid: bool,
    /// Wave 29A: the lockstep batched-decode sequence count (1 = the
    /// chain/prefill mode). [`set_batch_seqs`](Self::set_batch_seqs)
    /// switches the exact dispatch into per-seq replication mode; the
    /// carve must have been built with `n_seqs >= batch_seqs`
    /// ([`ExactScratchLayout::carve_exact_batched`]).
    batch_seqs: usize,
    /// Wave 29A: the chain-mode prefill state slot — one chain prefill
    /// per sequence writes its OWN GDN state / conv history / QSA KV pool
    /// / PLE conv history slot ([`set_seq_slot`](Self::set_seq_slot));
    /// 0 = the shared single-sequence behaviour.
    seq_slot: u32,
    /// Wave 97 / v0.2: true when constructed via
    /// [`new_with_bindings_exact_paged`](Self::new_with_bindings_exact_paged)
    /// (shared `ns_qsa = 1` physical QSA KV pool + device `qsa_page_table_dev`).
    paged_qsa_mode: bool,
    /// Wave 97 / v0.2: active physical slot map `[0..batch_seqs]` packed into
    /// `StepControlSlot::flags` (`FERRITE_CTRL_FLAG_SLOT_MAP`) for `C=1..=4`
    /// compacted continuous batching.
    active_slots: [u32; 4],
    /// Wave 97 / v0.2: host mirror of `qsa_page_table_dev` (`[n_seqs][pool_pages]`,
    /// unmapped entries = `u32::MAX`) for O(1) `qsa_slot_to_page` staging and
    /// coalesced page-table H2D updates.
    host_page_tables: Vec<Vec<u32>>,
    /// Wave 97 / v0.2: pinned host mirror (`[n_seqs * pool_pages] u32`) for
    /// zero-sync async H2D page-table updates on `self.stream`.
    host_pt_staging: Option<PinnedHost>,
    steps: u64,
}

/// Zero-fill `[start..end)` at device address `base` using GPU-speed
/// `hipMemsetAsync` when available, falling back to 4 MiB pageable H2D
/// chunks when `hipMemsetAsync` is absent (e.g. unit-test fake shims).
fn zero_device_span(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    base: u64,
    start: usize,
    end: usize,
) -> Result<(), EngineError> {
    if end <= start {
        return Ok(());
    }
    if rt.has_memset_async() {
        rt.memset_async(
            (base + start as u64) as *mut std::ffi::c_void,
            0,
            end - start,
            stream.handle(),
        )?;
        return Ok(());
    }
    let zero_chunk = vec![0u8; 4 * 1024 * 1024];
    let mut off = start;
    while off < end {
        let n = (end - off).min(zero_chunk.len());
        rt.memcpy_htod_async(
            (base + off as u64) as *mut std::ffi::c_void,
            zero_chunk.as_ptr() as *const std::ffi::c_void,
            n,
            stream.handle(),
        )?;
        off += n;
    }
    Ok(())
}

/// Paged continuous-batching QSA KV supports `i8` only; fail closed on `i4r`.
fn validate_paged_kv_dtype(dtype: ferrite_kv::KvDtype) -> Result<(), EngineError> {
    if dtype == ferrite_kv::KvDtype::I4R {
        return Err(EngineError::Backend(
            "FERRITE_QSA_KV_DTYPE=i4r is not supported in paged continuous-batching mode: paged QSA KV requires i8"
                .to_owned(),
        ));
    }
    Ok(())
}

impl Gfx1201LiveBackend {
    /// Build the live backend over `rt` and `kernels`:
    /// select the single `gfx1201` device, create the stream, `hipMalloc`
    /// and carve the arena (`capacity_bytes`), then freeze the arena and
    /// the allocation counters.
    pub fn new(
        rt: Arc<HipRuntime>,
        kernels: LoadedKernelTable,
        capacity_bytes: usize,
    ) -> Result<Self, EngineError> {
        select_gfx1201_device(&rt)?;
        let stream = HipStreamGuard::create(&rt)?;
        let mut arena = VramArena::new(&rt, capacity_bytes)?;
        // Startup carves — the last allocations before the freeze.
        let control_dev = arena.carve_bytes(std::mem::size_of::<StepControlSlot>(), 64)?;
        let ple_dev = arena.carve_f32(PLE_INJECT_WORDS)?;
        let samples_dev =
            arena.carve_bytes(SAMPLED_TOKEN_CAPACITY * std::mem::size_of::<u32>(), 256)?;
        // Wave 9 Slice C: pre-allocate the host embedding/readback buffers
        // once (pinned geometry; this route has no scratch planes).
        let pinned_cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let host_bufs = prealloc_host_buffers(&rt, &pinned_cfg, SAMPLED_TOKEN_CAPACITY);
        // Freeze: steady state admits no further carve or `hipMalloc`.
        arena.freeze();
        rt.counters.freeze();
        let has_hc_enter_bcast = kernels.kernel("ferrite_w86_hc_enter_broadcast_bf16").is_ok();
        Ok(Self {
            rt,
            stream,
            aux_stream: None,
            fork_event: None,
            join_event: None,
            fork_events: Vec::new(),
            join_events: Vec::new(),
            restore_done_event: None,
            restore_pending: AtomicBool::new(false),
            tap_ready_event: None,
            ingest_done_event: None,
            arena,
            arena_capacity: capacity_bytes,
            weight_region: 0,
            kernels,
            control_host: StepControlSlot::default(),
            control_pin: host_bufs.control_pin,
            control_dev,
            ple_dev,
            samples_dev,
            samples_host: vec![0u32; SAMPLED_TOKEN_CAPACITY],
            host_partial_logits: UnsafeCell::new(host_bufs.partial_logits),
            host_partial_ids: UnsafeCell::new(host_bufs.partial_ids),
            host_argmax_logits: host_bufs.argmax_logits,
            host_argmax_ids: host_bufs.argmax_ids,
            host_topk_logits: host_bufs.topk_logits,
            host_topk_ids: host_bufs.topk_ids,
            host_partials_synced: Cell::new(true),
            host_topk_synced: Cell::new(false),
            last_lm_batch_t: 0,
            host_embed_staging: host_bufs.embed_staging,
            host_qsa_staging: host_bufs.qsa_staging,
            host_moe_accum_zeros: vec![0u8; SAMPLED_TOKEN_CAPACITY * MOE_DOWN_HIDDEN as usize * 4],
            max_batch: SAMPLED_TOKEN_CAPACITY,
            cfg_snapshot: pinned_cfg.clone(),
            n_chunks: host_bufs.n_chunks,
            vocab_size: pinned_cfg.vocab_size as u32,
            hc_count: pinned_cfg.hc_count,
            hidden_size: pinned_cfg.hidden_size,
            gdn_n_k_heads: pinned_cfg.n_k_heads as u32,
            gdn_n_v_heads: pinned_cfg.n_v_heads.max(GDN_STATE_MIN_HEADS) as u32,
            scratch: None,
            exact_scratch: None,
            spec: None,
            spec_buf: None,
            spec_anchor_mode: true,
            spec_launch_counts: (0, 0, 0, 0),
            host_hc_q: vec![
                0.0f32;
                SAMPLED_TOKEN_CAPACITY * pinned_cfg.hc_count * pinned_cfg.hidden_size
            ],
            host_hc_out: vec![
                0.0f32;
                SAMPLED_TOKEN_CAPACITY * pinned_cfg.hc_count * pinned_cfg.hidden_size
            ],
            host_ple_e: host_bufs.ple_e,
            host_ckpt_staging: None,
            ple_prefaulted: false,
            bindings: None,
            tapes: HashMap::new(),
            mode: AqlDispatchMode::HipStream,
            tape_packet_count: 0,
            aql_tape_replays: 0,
            hip_graphs: HashMap::new(),
            hip_graph_enabled: false,
            hip_graph_replays: 0,
            exact_graphs: HashMap::new(),
            exact_graph_lru: HashMap::new(),
            exact_graph_seen: HashMap::new(),
            exact_hip_graph: exact_hip_graph_default(),
            wide_hip_graph: wide_hip_graph_default(),
            exact_hip_graph_replays: 0,
            exact_split_graphs: HashMap::new(),
            exact_split_graph_lru: HashMap::new(),
            graph_lru_tick: 0,
            max_exact_graphs: env_usize_default("FERRITE_MAX_EXACT_GRAPHS", DEFAULT_MAX_EXACT_GRAPHS),
            max_exact_split_graphs: env_usize_default(
                "FERRITE_MAX_EXACT_SPLIT_GRAPHS",
                DEFAULT_MAX_EXACT_SPLIT_GRAPHS,
            ),
            spec_ingest_overlap: spec_ingest_overlap_default(),
            has_hc_enter_bcast,
            prestaged_qsa_ctrl: None,
            prestaged_ctrl_snapshot: None,
            aql_tape_enabled: aql_tape_default(),
            aql_concurrent: aql_concurrent_default(),
            aql_init_failed: false,
            aql_state: None,
            exact_aql_tape_replays: 0,
            w92_qsa_idx: w92_qsa_idx_default(),
            w92_qsa_usel: w92_qsa_usel_default(),
            w92_pk_moe_lowt: w92_pk_moe_lowt_default(),
            w92_moe_prefetch: w92_moe_prefetch_default(),
            spec_restore: None,
            spec_restore_graph: spec_restore_graph_default(),
            zero_copy_gdn_restore: false,
            gdn_src_slots: [-1; 4],
            graph_fork: graph_fork_default(),
            restore_overlap: restore_overlap_default(),
            mall_prefetch: mall_prefetch_default(),
            pk_moe: pk_moe_default(),
            qsa_splitkv4: qsa_splitkv4_default(),
            qsa_gqa8: qsa_gqa8_default(),
            qsa_wmma: qsa_wmma_default(),
            qsa_pair: qsa_pair_default(),
            qsa_pair_splitkv: qsa_pair_splitkv_default(),
            qsa_split_sel: qsa_split_sel_default(),
            qsa_select_1024: qsa_select_1024_default(),
            hc_pf2: hc_pf2_default(),
            moe_w84: moe_w84_default(),
            hc_nonorm: hc_nonorm_default(),
            lm_argmax_gpu: lm_argmax_gpu_default(),
            lm_topk_gpu: lm_topk_gpu_default(),
            lm_head_screened: crate::forward_plan::lm_head_screened_default(),
            w88_qsa_lds: crate::forward_plan::w88_qsa_lds_default(),
            qsa_indexer: qsa_indexer_default(0),
            qsa_score_bucket: 0,
            qsa_sel_identity_rows: 0,
            host_positions_scratch: Vec::with_capacity(SAMPLED_TOKEN_CAPACITY),
            async_gdn_commit: async_gdn_commit_default(),
            gdn_fast_mid: gdn_fast_mid_default(),
            batch_seqs: 1,
            seq_slot: 0,
            paged_qsa_mode: false,
            active_slots: [0, 1, 2, 3],
            host_page_tables: Vec::new(),
            host_pt_staging: None,
            steps: 0,
        })
    }

    /// Build the live backend WITH the Wave 5 Slice B startup pieces:
    /// carve the 13 transient activation planes ([`ActivationScratchLayout`])
    /// before the freeze and resolve the weight bindings
    /// ([`ModelWeightBindings`]) over `plan` at the arena's base device
    /// pointer. Same contract as [`Gfx1201LiveBackend::new`] otherwise.
    ///
    /// Wave 17 Slice B: when `rad` is `Some`, the bindings resolve over the
    /// REPACKED device layout ([`ModelWeightBindings::from_upload_plan_with_rad`])
    /// so every companion scale address is bound and the addresses match
    /// what [`Gfx1201LiveBackend::upload_weights`] DMAs. `None` keeps the
    /// plan-only file-byte route (backwards compatible).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_bindings(
        rt: Arc<HipRuntime>,
        kernels: LoadedKernelTable,
        capacity_bytes: usize,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        plan: &WeightUploadPlan,
        rad: Option<&RadContainer>,
    ) -> Result<Self, EngineError> {
        select_gfx1201_device(&rt)?;
        let stream = HipStreamGuard::create(&rt)?;
        let mut arena = VramArena::new(&rt, capacity_bytes)?;
        // Startup carves — the control/Ple/samples slices first, then the
        // transient activation planes; the freeze locks the steady state.
        let control_dev = arena.carve_bytes(std::mem::size_of::<StepControlSlot>(), 64)?;
        let ple_dev = arena.carve_f32(PLE_INJECT_WORDS)?;
        let samples_dev =
            arena.carve_bytes(SAMPLED_TOKEN_CAPACITY * std::mem::size_of::<u32>(), 256)?;
        let scratch = ActivationScratchLayout::carve(&mut arena, cfg, max_t)
            .map_err(EngineError::Hal)?;
        // Wave 20: the recurrent kernel must launch exactly as many V
        // heads as the carved state planes hold (the 16-carve / 32-launch
        // mismatch overflowed gdn_state_pong 1 MiB into the grp_* planes).
        let carved_heads = gdn_state_heads(&scratch);
        if carved_heads != cfg.n_v_heads.max(GDN_STATE_MIN_HEADS) as u32 {
            return Err(EngineError::Backend(format!(
                "gdn_state planes hold {carved_heads} V heads but the kernel \
                 geometry expects {}",
                cfg.n_v_heads.max(GDN_STATE_MIN_HEADS)
            )));
        }
        // Wave 9 Slice C: pre-allocate the host embedding H2D staging and
        // the stage-2 partial readback buffers once, before the freeze.
        let max_batch = max_t.max(1);
        let host_bufs = prealloc_host_buffers(&rt, cfg, max_batch);
        // Wave 17 Slice B: with a `.rad`, reserve the repacked weight
        // region past every startup carve (control/PLE/samples + the
        // activation scratch), so the streaming upload can never stomp a
        // live plane, and resolve the bindings over the REPACKED device
        // layout so every companion scale table is bound and the addresses
        // match what upload_weights DMAs. Without a `.rad`, keep the
        // plan-only file-byte route at the arena base (Wave 5-16 contract).
        let weight_region = match rad {
            Some(container) => {
                let (_entries, dev_total) = compute_device_layout(container, plan)
                    .map_err(|e| EngineError::Backend(format!("device layout: {e}")))?;
                if dev_total > capacity_bytes as u64 {
                    return Err(EngineError::Backend(format!(
                        "arena capacity {capacity_bytes} B cannot hold the repacked weight \
                         stream ({dev_total} B)"
                    )));
                }
                let region = arena
                    .carve_bytes(dev_total as usize, VRAM_ALIGN as usize)
                    .map_err(|e| {
                        EngineError::Backend(format!(
                            "weight-region carve of {dev_total} B after the scratch: {e}"
                        ))
                    })?;
                region.byte_offset as u64
            }
            None => 0,
        };
        let bindings = match rad {
            Some(container) => ModelWeightBindings::from_upload_plan_with_rad(
                plan,
                container,
                arena.base_ptr() + weight_region,
                cfg.n_layers,
            ),
            None => {
                ModelWeightBindings::from_upload_plan(plan, arena.base_ptr(), cfg.n_layers)
            }
        }
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        arena.freeze();
        rt.counters.freeze();
        // Wave 18: zero-fill the entire carved activation scratch (in
        // <= 4 MiB chunks) so no uninitialized VRAM garbage is ever read,
        // then upload the startup constant tables and sync the stream.
        let scratch_start = scratch.slices()[0].byte_offset;
        // Wave 20: zero-fill to the EXACT end of the last carved slice
        // (max `byte_offset + byte_len` across every slice), so trailing
        // planes past `scratch_start` (the `grp_*` descriptors,
        // `dflash_scratch`) are provably wiped too.
        let scratch_end = scratch
            .slices()
            .iter()
            .map(|s| s.byte_offset + s.byte_len)
            .max()
            .unwrap_or(0);
        zero_device_span(&rt, &stream, arena.base_ptr(), scratch_start, scratch_end)?;
        /// Native-endian byte view of a POD slice (x86 host == gfx1201).
        fn bytes_of<T>(v: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
        }
        let upload = |slice: &VramSlice, bytes: &[u8]| -> Result<(), EngineError> {
            rt.memcpy_htod_async(
                arena.slice_device_ptr(slice) as *mut std::ffi::c_void,
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len().min(slice.byte_len),
                stream.handle(),
            )?;
            Ok(())
        };
        // MoE slot -> token ids: [0 x top_k, 1 x top_k, ...].
        let slot_tok: Vec<u32> = (0..max_batch)
            .flat_map(|tok| std::iter::repeat(tok as u32).take(cfg.experts_top_k))
            .collect();
        upload(&scratch.slot_tok_ids, bytes_of(&slot_tok))?;
        // QSA page selection: every token reads 1 page (page 0 — the
        // selected-pages plane is already zeroed by the scratch wipe).
        let num_sel: Vec<u32> = vec![1u32; max_batch];
        upload(&scratch.qsa_num_sel_pages, bytes_of(&num_sel))?;
        // Real NeoX RoPE cos/sin planes [QSA_ROPE_ROWS, 32] f32
        // (theta = 1_000_000, freq_i = theta^(-2i/64); Wave 78A: the
        // shared `rope_*` helpers — the on-the-fly kernel branch mirrors
        // the same formula).
        let mut rope_cos = vec![0f32; QSA_ROPE_ROWS * 32];
        let mut rope_sin = vec![0f32; QSA_ROPE_ROWS * 32];
        for pos in 0..QSA_ROPE_ROWS {
            for i in 0..32 {
                rope_cos[pos * 32 + i] = rope_cos_at(pos as u32, 1_000_000.0, i);
                rope_sin[pos * 32 + i] = rope_sin_at(pos as u32, 1_000_000.0, i);
            }
        }
        upload(&scratch.qsa_rope_cos, bytes_of(&rope_cos))?;
        upload(&scratch.qsa_rope_sin, bytes_of(&rope_sin))?;
        // Safe default grouped descriptors: one valid slot per group —
        // prevents the `m_cnt - 1u` underflow in the grouped kernels when
        // T >= 4 (before the live bucketer rewrites them per step).
        let max_groups = max_batch * crate::scheduler::MOE_TOP_K;
        let grp_counts: Vec<u32> = vec![1u32; max_groups];
        let grp_exp_ids: Vec<u32> = (0..max_groups).map(|g| (g % 256) as u32).collect();
        let mut grp_tok_ids = vec![0u32; max_groups * crate::scheduler::MOE_TILE_M];
        let mut grp_out_slots = vec![0u32; max_groups * crate::scheduler::MOE_TILE_M];
        let mut grp_in_slots = vec![0u32; max_groups * crate::scheduler::MOE_TILE_M];
        let mut grp_weights = vec![0f32; max_groups * crate::scheduler::MOE_TILE_M];
        for g in 0..max_groups {
            grp_tok_ids[g * crate::scheduler::MOE_TILE_M] =
                (g / crate::scheduler::MOE_TOP_K).min(max_batch - 1) as u32;
            grp_out_slots[g * crate::scheduler::MOE_TILE_M] = g as u32;
            grp_in_slots[g * crate::scheduler::MOE_TILE_M] = g as u32;
            grp_weights[g * crate::scheduler::MOE_TILE_M] = 0.125f32;
        }
        upload(&scratch.grp_counts, bytes_of(&grp_counts))?;
        upload(&scratch.grp_exp_ids, bytes_of(&grp_exp_ids))?;
        upload(&scratch.grp_tok_ids, bytes_of(&grp_tok_ids))?;
        upload(&scratch.grp_out_slots, bytes_of(&grp_out_slots))?;
        upload(&scratch.grp_in_slots, bytes_of(&grp_in_slots))?;
        upload(&scratch.grp_weights, bytes_of(&grp_weights))?;
        stream.synchronize()?;
        let has_hc_enter_bcast = kernels.kernel("ferrite_w86_hc_enter_broadcast_bf16").is_ok();
        Ok(Self {
            rt,
            stream,
            aux_stream: None,
            fork_event: None,
            join_event: None,
            fork_events: Vec::new(),
            join_events: Vec::new(),
            restore_done_event: None,
            restore_pending: AtomicBool::new(false),
            tap_ready_event: None,
            ingest_done_event: None,
            arena,
            arena_capacity: capacity_bytes,
            weight_region,
            kernels,
            control_host: StepControlSlot::default(),
            control_pin: host_bufs.control_pin,
            control_dev,
            ple_dev,
            samples_dev,
            samples_host: vec![0u32; SAMPLED_TOKEN_CAPACITY],
            host_partial_logits: UnsafeCell::new(host_bufs.partial_logits),
            host_partial_ids: UnsafeCell::new(host_bufs.partial_ids),
            host_argmax_logits: host_bufs.argmax_logits,
            host_argmax_ids: host_bufs.argmax_ids,
            host_topk_logits: host_bufs.topk_logits,
            host_topk_ids: host_bufs.topk_ids,
            host_partials_synced: Cell::new(true),
            host_topk_synced: Cell::new(false),
            last_lm_batch_t: 0,
            host_embed_staging: host_bufs.embed_staging,
            host_qsa_staging: host_bufs.qsa_staging,
            host_moe_accum_zeros: vec![0u8; max_batch * MOE_DOWN_HIDDEN as usize * 4],
            max_batch,
            cfg_snapshot: cfg.clone(),
            n_chunks: host_bufs.n_chunks,
            vocab_size: cfg.vocab_size as u32,
            hc_count: cfg.hc_count,
            hidden_size: cfg.hidden_size,
            gdn_n_k_heads: cfg.n_k_heads as u32,
            gdn_n_v_heads: cfg.n_v_heads.max(GDN_STATE_MIN_HEADS) as u32,
            scratch: Some(scratch),
            exact_scratch: None,
            spec: None,
            spec_buf: None,
            spec_anchor_mode: true,
            spec_launch_counts: (0, 0, 0, 0),
            host_hc_q: vec![0.0f32; max_batch * cfg.hc_count * cfg.hidden_size],
            host_hc_out: vec![0.0f32; max_batch * cfg.hc_count * cfg.hidden_size],
            host_ple_e: host_bufs.ple_e,
            host_ckpt_staging: None,
            ple_prefaulted: false,
            bindings: Some(bindings),
            tapes: HashMap::new(),
            mode: AqlDispatchMode::HipStream,
            tape_packet_count: 0,
            aql_tape_replays: 0,
            hip_graphs: HashMap::new(),
            hip_graph_enabled: false,
            hip_graph_replays: 0,
            exact_graphs: HashMap::new(),
            exact_graph_lru: HashMap::new(),
            exact_graph_seen: HashMap::new(),
            exact_hip_graph: exact_hip_graph_default(),
            wide_hip_graph: wide_hip_graph_default(),
            exact_hip_graph_replays: 0,
            exact_split_graphs: HashMap::new(),
            exact_split_graph_lru: HashMap::new(),
            graph_lru_tick: 0,
            max_exact_graphs: env_usize_default("FERRITE_MAX_EXACT_GRAPHS", DEFAULT_MAX_EXACT_GRAPHS),
            max_exact_split_graphs: env_usize_default(
                "FERRITE_MAX_EXACT_SPLIT_GRAPHS",
                DEFAULT_MAX_EXACT_SPLIT_GRAPHS,
            ),
            spec_ingest_overlap: spec_ingest_overlap_default(),
            has_hc_enter_bcast,
            prestaged_qsa_ctrl: None,
            prestaged_ctrl_snapshot: None,
            aql_tape_enabled: aql_tape_default(),
            aql_concurrent: aql_concurrent_default(),
            aql_init_failed: false,
            aql_state: None,
            exact_aql_tape_replays: 0,
            w92_qsa_idx: w92_qsa_idx_default(),
            w92_qsa_usel: w92_qsa_usel_default(),
            w92_pk_moe_lowt: w92_pk_moe_lowt_default(),
            w92_moe_prefetch: w92_moe_prefetch_default(),
            spec_restore: None,
            spec_restore_graph: spec_restore_graph_default(),
            zero_copy_gdn_restore: false,
            gdn_src_slots: [-1; 4],
            graph_fork: graph_fork_default(),
            restore_overlap: restore_overlap_default(),
            mall_prefetch: mall_prefetch_default(),
            pk_moe: pk_moe_default(),
            qsa_splitkv4: qsa_splitkv4_default(),
            qsa_gqa8: qsa_gqa8_default(),
            qsa_wmma: qsa_wmma_default(),
            qsa_pair: qsa_pair_default(),
            qsa_pair_splitkv: qsa_pair_splitkv_default(),
            qsa_split_sel: qsa_split_sel_default(),
            qsa_select_1024: qsa_select_1024_default(),
            hc_pf2: hc_pf2_default(),
            moe_w84: moe_w84_default(),
            hc_nonorm: hc_nonorm_default(),
            lm_argmax_gpu: lm_argmax_gpu_default(),
            lm_topk_gpu: lm_topk_gpu_default(),
            lm_head_screened: crate::forward_plan::lm_head_screened_default(),
            w88_qsa_lds: crate::forward_plan::w88_qsa_lds_default(),
            qsa_indexer: qsa_indexer_default(0),
            qsa_score_bucket: 0,
            qsa_sel_identity_rows: 0,
            host_positions_scratch: Vec::with_capacity(max_batch),
            async_gdn_commit: async_gdn_commit_default(),
            gdn_fast_mid: gdn_fast_mid_default(),
            batch_seqs: 1,
            seq_slot: 0,
            paged_qsa_mode: false,
            active_slots: [0, 1, 2, 3],
            host_page_tables: Vec::new(),
            host_pt_staging: None,
            steps: 0,
        })
    }

    /// The carved transient activation planes (Wave 5 Slice B; `None`
    /// without [`Gfx1201LiveBackend::new_with_bindings`]).
    pub const fn scratch(&self) -> &Option<ActivationScratchLayout> {
        &self.scratch
    }

    /// Wave 20: the GDN head geometry this backend launches with
    /// (`n_k_heads`, `n_v_heads`) — observability / tests; `n_v_heads`
    /// always equals the carved `gdn_state_*` plane capacity.
    pub const fn gdn_heads(&self) -> (u32, u32) {
        (self.gdn_n_k_heads, self.gdn_n_v_heads)
    }

    /// The resolved weight bindings (Wave 5 Slice B; `None` without
    /// [`Gfx1201LiveBackend::new_with_bindings`]).
    pub const fn bindings(&self) -> &Option<ModelWeightBindings> {
        &self.bindings
    }

    /// Wave 19: swap the resolved weight bindings after construction. The
    /// `--full-trunk-smoke` harness needs bindings resolved over a SECOND
    /// mapped allocation (the full-vocab LM head reads 250 MiB past the
    /// 64 MiB arena); the carves, zero-fill and descriptor uploads of
    /// `new_with_bindings` stay valid — only the address table changes.
    pub fn set_bindings(&mut self, bindings: ModelWeightBindings) {
        self.bindings = Some(bindings);
        self.invalidate_exact_caches();
    }

    /// Wave 17 Slice B: byte offset inside the arena where the repacked
    /// weight streams start (`0` on the plan-only route). The bindings'
    /// `vram_base` equals `arena.base_ptr() + weight_region_offset()`.
    pub const fn weight_region_offset(&self) -> u64 {
        self.weight_region
    }


    /// The resolved kernel table (observability / tests).
    pub const fn kernels(&self) -> &LoadedKernelTable {
        &self.kernels
    }

    /// Wave 32A: raw handle of the backend's HIP stream, so the DFlash2
    /// drafter runner launches on the SAME stream as the trunk (no
    /// cross-stream events needed; every trunk step already ends synced).
    #[must_use]
    pub fn stream_handle(&self) -> *mut std::os::raw::c_void {
        self.stream.handle()
    }

    /// Wave 32A: reopen the setup allocation window for the caller's
    /// one-time DFlash2 runner buffers; [`Gfx1201LiveBackend::freeze_allocs`]
    /// closes it again before the decode loop starts.
    pub fn open_setup_window(&self) {
        self.rt.counters.unfreeze();
    }

    /// Wave 32A: re-freeze the allocation counters (zero-alloc steady
    /// state for the decode loop).
    pub fn freeze_allocs(&self) {
        self.rt.counters.freeze();
    }

    /// Wave 32A: device address of the `dfsrc_taps` exact-scratch plane
    /// (`None` when the exact scratch is not carved).
    #[must_use]
    pub fn exact_dfsrc_taps_dev(&self) -> Option<u64> {
        self.exact_scratch
            .as_ref()
            .map(|e| self.arena.slice_device_ptr(&e.dfsrc_taps))
    }

    /// The frozen arena (observability / tests).
    pub const fn arena(&self) -> &VramArena {
        &self.arena
    }

    /// Mutable frozen arena (the steady-state carve contract is tested
    /// through it: a post-freeze carve fails with `SteadyStateAlloc`).
    pub const fn arena_mut(&mut self) -> &mut VramArena {
        &mut self.arena
    }

    /// Steps executed so far.
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Packets of the cached one-step tape for batch width `batch_t`
    /// (observability / tests).
    pub fn tape_len(&self, batch_t: usize) -> usize {
        self.tapes.get(&batch_t).map_or(0, |tape| tape.len())
    }

    /// The recorded one-step tape for batch width `batch_t`
    /// (observability / tests; `None` while uncached).
    pub fn tape(&self, batch_t: usize) -> Option<&AqlTape> {
        self.tapes.get(&batch_t)
    }

    /// The current steady-state dispatch mode (Wave 8 Slice B).
    pub const fn mode(&self) -> AqlDispatchMode {
        self.mode
    }

    /// Select the steady-state dispatch mode (Wave 8 Slice B). The tape is
    /// recorded in both modes; [`AqlDispatchMode::AqlRing`] only changes
    /// what the live loop does with it (ring replay vs HIP re-launch).
    pub const fn set_mode(&mut self, mode: AqlDispatchMode) {
        self.mode = mode;
    }

    /// Successful [`Gfx1201LiveBackend::replay_tape_into_ring`] calls
    /// (Wave 8 Slice B steady-state replay counter).
    pub const fn aql_tape_replays(&self) -> u64 {
        self.aql_tape_replays
    }

    /// Exact packet count of the recorded tape, re-tracked on every
    /// steady-state step (Wave 8 Slice B replay hook; `0` before step 1).
    pub const fn tape_packet_count(&self) -> usize {
        self.tape_packet_count
    }

    /// Wave 15 Slice A: whether the HIP Graph capture/replay path is on
    /// (off = per-step `hipModuleLaunchKernel` launches, the Wave 4 path).
    pub const fn hip_graph_enabled(&self) -> bool {
        self.hip_graph_enabled
    }

    /// Wave 15 Slice A: select the HIP Graph capture/replay path. Turning
    /// it on mid-run keeps any graphs already captured; turning it off
    /// keeps the cached executables (they release on backend drop).
    pub const fn set_hip_graph_enabled(&mut self, enabled: bool) {
        self.hip_graph_enabled = enabled;
    }

    /// Successful `hipGraphLaunch` replays of the cached per-batch-width
    /// graphs (Wave 15 Slice A steady-state replay counter).
    pub const fn hip_graph_replays(&self) -> u64 {
        self.hip_graph_replays
    }

    /// Number of cached instantiated graphs (one per captured batch width;
    /// the legacy tape's per-batch-width cache).
    pub fn hip_graph_count(&self) -> usize {
        self.hip_graphs.len()
    }

    /// Wave 32B: the exact-trunk capture/replay policy (default ON;
    /// `FERRITE_NO_HIP_GRAPH=1` or [`set_exact_hip_graph`](Self::set_exact_hip_graph)
    /// opts out — the uncaptured dispatch is the bit-exactness reference).
    pub const fn exact_hip_graph(&self) -> bool {
        self.exact_hip_graph
    }

    /// Wave 32B: runtime switch for the exact-trunk graph policy (the
    /// profiler's replay-vs-direct bit-exactness leg flips it mid-process;
    /// cached graphs stay valid — replay and direct dispatch read the same
    /// frozen pointers).
    pub fn set_exact_hip_graph(&mut self, enabled: bool) {
        self.exact_hip_graph = enabled;
    }

    /// Wave 88: enable/disable HIP graph capture/replay for wide prefill chunks (`batch_tokens >= 256`).
    pub fn set_wide_hip_graph(&mut self, enabled: bool) {
        self.wide_hip_graph = enabled;
    }

    /// Wave 88: whether HIP graph capture/replay is enabled for wide prefill chunks (`batch_tokens >= 256`).
    #[must_use]
    pub const fn wide_hip_graph_enabled(&self) -> bool {
        self.wide_hip_graph
    }

    /// Wave 58A D1: switch the speculative-rollback restore between the
    /// eager burst (2-6 launches, the bit-exactness reference) and the
    /// captured ONE-hipGraphLaunch replay. `FERRITE_NO_SPEC_GRAPH=1` is the
    /// env opt-out.
    pub fn set_spec_restore_graph(&mut self, enabled: bool) {
        self.spec_restore_graph = enabled;
    }

    /// Wave 58A D1: the spec-restore graph policy.
    pub const fn spec_restore_graph_enabled(&self) -> bool {
        self.spec_restore_graph
    }

    /// Wave 69A: enable/disable multi-stream `hipGraph` fork/join.
    pub fn set_graph_fork(&mut self, enabled: bool) {
        self.graph_fork = enabled;
    }

    /// Wave 69A: whether multi-stream `hipGraph` fork/join is enabled.
    pub const fn graph_fork_enabled(&self) -> bool {
        self.graph_fork
    }

    /// Wave 69A: enable/disable overlapping `restore_spec_state_seqs` onto
    /// `aux_stream`.
    pub fn set_restore_overlap(&mut self, enabled: bool) {
        self.restore_overlap = enabled;
    }

    /// Wave 75E A: enable/disable async GDN commit overlap (two-slot ctrl /
    /// staging rotation on the ONE `aux_stream` side stream, no inflight-guard
    /// sync). Switching clears the captured restore graphs: the baked ctrl
    /// slot pointers change with the rotation mode.
    pub fn set_async_gdn_commit(&mut self, enabled: bool) {
        if self.async_gdn_commit != enabled {
            self.async_gdn_commit = enabled;
            if let Some(sr) = self.spec_restore.as_mut() {
                sr.graphs.clear();
                sr.seen.clear();
                sr.toggle = false;
            }
        }
    }

    /// Wave 75E A: whether async GDN commit overlap is enabled.
    #[must_use]
    pub const fn async_gdn_commit_enabled(&self) -> bool {
        self.async_gdn_commit
    }

    /// Wave 75E B: enable/disable the streamlined GDN middle (T=1 pre-step
    /// PLE snapshot skip).
    pub fn set_gdn_fast_mid(&mut self, enabled: bool) {
        self.gdn_fast_mid = enabled;
    }

    /// Wave 75E B: whether the streamlined GDN middle is enabled.
    #[must_use]
    pub const fn gdn_fast_mid_enabled(&self) -> bool {
        self.gdn_fast_mid
    }

    /// Wave 70A: enable/disable zero-copy GDN snapshot restore (eliminates
    /// `ferrite_w58_spec_restore_state` by passing the per-sequence snapshot slot
    /// directly to `ferrite_w58_gdn_conv_recurrent_spec` via `StepControlSlot`).
    pub fn set_zero_copy_gdn_restore(&mut self, enabled: bool) {
        if self.zero_copy_gdn_restore != enabled {
            self.zero_copy_gdn_restore = enabled;
            self.prestaged_qsa_ctrl = None;
            self.prestaged_ctrl_snapshot = None;
            if let Some(sr) = self.spec_restore.as_mut() {
                sr.graphs.clear();
                sr.seen.clear();
            }
        }
    }

    /// Wave 70A: whether zero-copy GDN snapshot restore is enabled.
    #[must_use]
    pub const fn zero_copy_gdn_restore_enabled(&self) -> bool {
        self.zero_copy_gdn_restore
    }

    /// Wave 70A: per-sequence GDN source slot (`-1` = live `gdn_state_all`,
    /// `k >= 0` = `gdn_state_snaps[seq][k]`).
    #[must_use]
    pub const fn gdn_src_slots(&self) -> [i32; 4] {
        self.gdn_src_slots
    }

    /// Wave 69A: whether `restore_spec_state_seqs` overlap is enabled.
    pub const fn restore_overlap_enabled(&self) -> bool {
        self.restore_overlap
    }

    /// Wave 92: clear all cached exact-trunk HIP graphs, split graphs, seen
    /// counters, compiled HSA AQL tapes, and prestaged input cache.
    fn invalidate_exact_caches(&mut self) {
        self.exact_graphs.clear();
        self.exact_graph_lru.clear();
        self.exact_graph_seen.clear();
        self.exact_split_graphs.clear();
        self.exact_split_graph_lru.clear();
        self.graph_lru_tick = 0;
        if let Some(aql) = self.aql_state.as_mut() {
            aql.tapes.clear();
            aql.tape_lru.clear();
            aql.lru_tick = 0;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
    }

    fn prune_exact_graph_seen_if_full(&mut self, key: &ExactGraphKey) {
        if self.exact_graph_seen.len() >= MAX_EXACT_GRAPH_SEEN
            && !self.exact_graph_seen.contains_key(key)
        {
            let exact_graphs = &self.exact_graphs;
            let exact_split_graphs = &self.exact_split_graphs;
            let aql_tapes = self.aql_state.as_ref().map(|a| &a.tapes);
            self.exact_graph_seen.retain(|k, _| {
                exact_graphs.contains_key(k)
                    || exact_split_graphs.contains_key(k)
                    || aql_tapes.is_some_and(|t| t.contains_key(k))
            });
            if self.exact_graph_seen.len() >= MAX_EXACT_GRAPH_SEEN {
                self.exact_graph_seen.clear();
            }
        }
    }

    fn bump_exact_graph_seen(&mut self, key: ExactGraphKey) -> u32 {
        self.prune_exact_graph_seen_if_full(&key);
        let e = self.exact_graph_seen.entry(key).or_insert(0);
        *e += 1;
        *e
    }

    fn mark_exact_graph_seen(&mut self, key: ExactGraphKey, count: u32) {
        self.prune_exact_graph_seen_if_full(&key);
        self.exact_graph_seen.insert(key, count);
    }

    fn w92_plan_options(&self) -> ForwardPlanOptions {
        let (gdn_in_proj_affine_i8, qsa_qg_proj_affine_i8) = self
            .bindings
            .as_ref()
            .map(|b| (b.gdn_in_proj_affine_i8, b.qsa_qg_proj_affine_i8))
            .unwrap_or((false, false));
        ForwardPlanOptions {
            use_w92_pk_moe_lowt: self.w92_pk_moe_lowt,
            use_w92_moe_prefetch: self.w92_moe_prefetch,
            gdn_in_proj_affine_i8,
            qsa_qg_proj_affine_i8,
        }
    }

    /// Wave 75D: enable/disable `gfx1201` L2/MALL weight prefetch twins
    /// (clears cached exact-trunk graphs when toggled).
    pub fn set_mall_prefetch(&mut self, enabled: bool) {
        if self.mall_prefetch != enabled {
            self.mall_prefetch = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 75D: whether `FERRITE_MALL_PREFETCH` is enabled.
    #[must_use]
    pub const fn mall_prefetch_enabled(&self) -> bool {
        self.mall_prefetch
    }

    /// Wave 79C: enable/disable 4-wave split-KV exact QSA attention
    /// (clears cached exact-trunk graphs when toggled).
    pub fn set_qsa_splitkv4(&mut self, enabled: bool) {
        if self.qsa_splitkv4 != enabled {
            self.qsa_splitkv4 = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 79C: whether `FERRITE_QSA_SPLITKV4` is enabled.
    #[must_use]
    pub const fn qsa_splitkv4_enabled(&self) -> bool {
        self.qsa_splitkv4
    }

    /// Wave 81: enable/disable GQA-8 shared-KV exact QSA attention at `T >= 16`.
    pub fn set_qsa_gqa8(&mut self, enabled: bool) {
        if self.qsa_gqa8 != enabled {
            self.qsa_gqa8 = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 81: whether GQA-8 shared-KV exact QSA attention is enabled.
    #[must_use]
    pub const fn qsa_gqa8_enabled(&self) -> bool {
        self.qsa_gqa8
    }

    /// Wave 81 Phase 2: enable/disable BF16-WMMA GQA-8 exact QSA attention.
    pub fn set_qsa_wmma(&mut self, enabled: bool) {
        if self.qsa_wmma != enabled {
            self.qsa_wmma = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 81 Phase 2: whether BF16-WMMA GQA-8 exact QSA attention is enabled.
    #[must_use]
    pub const fn qsa_wmma_enabled(&self) -> bool {
        self.qsa_wmma
    }

    /// Wave 81 Phase 3: enable/disable zero-LDS BQ=2 QSA pair kernel.
    pub fn set_qsa_pair(&mut self, enabled: bool) {
        if self.qsa_pair != enabled {
            self.qsa_pair = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 81 Phase 3: whether zero-LDS BQ=2 QSA pair kernel is enabled.
    #[must_use]
    pub const fn qsa_pair_enabled(&self) -> bool {
        self.qsa_pair
    }

    /// Wave 83: enable/disable split-KV BQ=2 QSA pair decode (clears cached graphs).
    pub fn set_qsa_pair_splitkv(&mut self, enabled: bool) {
        if self.qsa_pair_splitkv != enabled {
            self.qsa_pair_splitkv = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 83: whether split-KV BQ=2 QSA pair decode is enabled.
    #[must_use]
    pub const fn qsa_pair_splitkv_enabled(&self) -> bool {
        self.qsa_pair_splitkv
    }

    /// Wave 83: enable/disable split-block 8-chunk QSA top-512 select (clears cached graphs).
    pub fn set_qsa_split_sel(&mut self, enabled: bool) {
        if self.qsa_split_sel != enabled {
            self.qsa_split_sel = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 83: whether split-block 8-chunk QSA top-512 select is enabled.
    #[must_use]
    pub const fn qsa_split_sel_enabled(&self) -> bool {
        self.qsa_split_sel
    }

    /// Wave 84: enable/disable 1024-thread LDS-cached QSA top-512 select (clears cached graphs).
    pub fn set_qsa_select_1024(&mut self, enabled: bool) {
        if self.qsa_select_1024 != enabled {
            self.qsa_select_1024 = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 84: whether 1024-thread LDS-cached QSA top-512 select is enabled.
    #[must_use]
    pub const fn qsa_select_1024_enabled(&self) -> bool {
        self.qsa_select_1024
    }

    /// Wave 84: enable/disable PF2/PF3 HC prefill pipeline (clears cached graphs).
    pub fn set_hc_pf2(&mut self, enabled: bool) {
        if self.hc_pf2 != enabled {
            self.hc_pf2 = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 84: whether PF2/PF3 HC prefill pipeline is enabled.
    #[must_use]
    pub const fn hc_pf2_enabled(&self) -> bool {
        self.hc_pf2
    }

    /// Wave 84: enable/disable split-bf16 MoE + atomic-down + combined HC write (clears cached graphs).
    pub fn set_moe_w84(&mut self, enabled: bool) {
        if self.moe_w84 != enabled {
            self.moe_w84 = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 84: whether Wave 84 split-bf16 MoE + atomic-down pipeline is enabled.
    #[must_use]
    pub const fn moe_w84_enabled(&self) -> bool {
        self.moe_w84
    }

    /// Wave 87: enable/disable OutNorm-eliminated wide-prefill HC (`T >= 512`, clears cached graphs).
    pub fn set_hc_nonorm(&mut self, enabled: bool) {
        if self.hc_nonorm != enabled {
            self.hc_nonorm = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 87: whether OutNorm-eliminated wide-prefill HC is enabled.
    #[must_use]
    pub const fn hc_nonorm_enabled(&self) -> bool {
        self.hc_nonorm
    }

    /// Wave 87: enable/disable on-GPU greedy LM-head argmax fold (clears cached graphs).
    pub fn set_lm_argmax_gpu(&mut self, enabled: bool) {
        if self.lm_argmax_gpu != enabled {
            self.lm_argmax_gpu = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 87: whether on-GPU greedy LM-head argmax fold is enabled.
    #[must_use]
    pub const fn lm_argmax_gpu_enabled(&self) -> bool {
        self.lm_argmax_gpu
    }

    /// Wave 88 / 89: enable/disable on-GPU stage-2 top-64 + argmax fold.
    /// Keyed in [`ExactGraphKey`], so toggling never clears cached graphs.
    pub fn set_lm_topk_gpu(&mut self, enabled: bool) {
        self.lm_topk_gpu = enabled;
    }

    /// Wave 88: whether on-GPU stage-2 top-64 + argmax fold is enabled.
    #[must_use]
    pub const fn lm_topk_gpu_enabled(&self) -> bool {
        self.lm_topk_gpu
    }

    /// Wave 89: enable/disable two-stage screened nibble-plane LM head.
    /// Keyed in [`ExactGraphKey`], so toggling never clears cached graphs.
    pub fn set_lm_head_screened(&mut self, enabled: bool) {
        self.lm_head_screened = enabled;
    }

    /// Wave 89: whether two-stage screened nibble-plane LM head is enabled.
    #[must_use]
    pub const fn lm_head_screened_enabled(&self) -> bool {
        self.lm_head_screened
    }

    /// Wave 88: enable/disable LDS-staged QSA pair attention kernel (clears cached graphs).
    pub fn set_w88_qsa_lds(&mut self, enabled: bool) {
        if self.w88_qsa_lds != enabled {
            self.w88_qsa_lds = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 88: whether LDS-staged QSA pair attention kernel is enabled.
    #[must_use]
    pub const fn w88_qsa_lds_enabled(&self) -> bool {
        self.w88_qsa_lds
    }

    /// Wave 80: enable/disable real QSA top-512 block indexer (clears cached graphs).
    pub fn set_qsa_indexer(&mut self, enabled: bool) {
        if self.qsa_indexer != enabled {
            self.qsa_indexer = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 80: whether the real QSA top-512 block indexer is enabled.
    #[must_use]
    pub const fn qsa_indexer_enabled(&self) -> bool {
        self.qsa_indexer
    }

    /// Wave 92: mutable slice into pinned `host_ple_e` (`words` BF16 elements)
    /// so callers can gather directly into pinned host staging (`PleSeam::GpuHostPinned`).
    pub fn host_ple_e_mut_slice(&mut self, words: usize) -> Result<&mut [u16], RuntimeError> {
        let need_bytes = words.checked_mul(std::mem::size_of::<u16>()).ok_or_else(|| {
            RuntimeError::Backend("host_ple_e_mut_slice: byte length overflow".to_owned())
        })?;
        if need_bytes > self.host_ple_e.bytes() {
            return Err(RuntimeError::Backend(format!(
                "host_ple_e_mut_slice: {words} words ({need_bytes} B) exceeds pinned buffer ({} B)",
                self.host_ple_e.bytes()
            )));
        }
        Ok(unsafe {
            std::slice::from_raw_parts_mut(self.host_ple_e.as_mut_ptr().cast::<u16>(), words)
        })
    }

    /// Wave 92: pre-stage QSA position/page planes and `StepControlSlot` H2D ahead of
    /// [`execute_exact_trunk_step_positions`](Self::execute_exact_trunk_step_positions)
    /// so steady state skips duplicate uploads.
    pub fn prestage_step_inputs(
        &mut self,
        step_ctrl: StepControlSlot,
        positions: &[u32],
        queue_h2d: bool,
    ) -> Result<(), RuntimeError> {
        let batch_tokens = positions.len();
        if batch_tokens > self.max_batch {
            return Err(RuntimeError::BatchTooLarge {
                batch: batch_tokens,
                max_batch: self.max_batch,
            });
        }
        if !queue_h2d || batch_tokens == 0 {
            self.prestaged_qsa_ctrl = None;
            self.prestaged_ctrl_snapshot = None;
            return Ok(());
        }
        self.qsa_upload_planes(positions)?;
        let batched = self.batch_seqs > 1;
        let ctrl_batch = if self.paged_qsa_mode {
            let c = self.batch_seqs.clamp(1, 4);
            (batch_tokens / c).max(1)
        } else if self.spec.is_some() && self.spec_anchor_mode {
            DF_BLOCK.min(batch_tokens)
        } else if batched {
            1
        } else {
            batch_tokens
        };
        let ctrl_pos_n = if batched && self.spec.is_none() && !self.paged_qsa_mode {
            1
        } else {
            4
        };
        self.push_exact_control(
            step_ctrl,
            ctrl_batch,
            &positions[..positions.len().min(ctrl_pos_n)],
        )?;
        self.prestaged_qsa_ctrl = Some((positions.to_vec(), step_ctrl, true));
        self.prestaged_ctrl_snapshot = Some((
            self.batch_seqs,
            self.active_slots,
            self.gdn_src_slots,
            self.spec.is_some(),
            self.spec_anchor_mode,
            self.zero_copy_gdn_restore,
            self.steps,
        ));
        Ok(())
    }

    /// Wave 92: enable/disable split-graph speculative `ingest` overlap (`FERRITE_SPEC_INGEST_OVERLAP=1`).
    pub fn set_spec_ingest_overlap(&mut self, on: bool) {
        self.spec_ingest_overlap = on;
    }

    /// Wave 92: whether split-graph speculative `ingest` overlap is enabled.
    #[must_use]
    pub const fn spec_ingest_overlap_enabled(&self) -> bool {
        self.spec_ingest_overlap
    }

    /// Wave 92: raw handle of `ingest_done_event` (when created).
    #[must_use]
    pub fn ingest_done_event_handle(&self) -> Option<*mut std::ffi::c_void> {
        self.ingest_done_event.as_ref().map(|e| e.handle())
    }

    /// Wave 92: enable/disable direct HSA AQL `OwnedAqlPassTape` dispatch (`FERRITE_AQL_TAPE=1`).
    pub fn set_aql_tape_enabled(&mut self, enabled: bool) {
        self.aql_tape_enabled = enabled;
    }

    /// Wave 92: whether direct HSA AQL `OwnedAqlPassTape` dispatch is enabled.
    #[must_use]
    pub const fn aql_tape_enabled(&self) -> bool {
        self.aql_tape_enabled
    }

    /// Wave 92: successful direct HSA AQL `OwnedAqlPassTape` submissions.
    #[must_use]
    pub const fn exact_aql_tape_replays(&self) -> u64 {
        self.exact_aql_tape_replays
    }

    /// Wave 92: enable/disable 180K QSA indexer score/select kernels (clears cached graphs/tapes).
    pub fn set_w92_qsa_idx(&mut self, on: bool) {
        if self.w92_qsa_idx != on {
            self.w92_qsa_idx = on;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 92: whether Wave 92 180K QSA indexer kernels are enabled.
    #[must_use]
    pub const fn w92_qsa_idx_enabled(&self) -> bool {
        self.w92_qsa_idx
    }

    /// Wave 92: enable/disable QSA USEL union-table prefill attention (clears cached graphs/tapes).
    pub fn set_w92_qsa_usel(&mut self, on: bool) {
        if self.w92_qsa_usel != on {
            self.w92_qsa_usel = on;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 92: whether Wave 92 QSA USEL prefill attention is enabled.
    #[must_use]
    pub const fn w92_qsa_usel_enabled(&self) -> bool {
        self.w92_qsa_usel
    }

    /// Wave 92: enable/disable low-T persistent MoE (`ferrite_w92_pk_moe_u4_lowt`, clears cached graphs/tapes).
    pub fn set_w92_pk_moe_lowt(&mut self, on: bool) {
        if self.w92_pk_moe_lowt != on {
            self.w92_pk_moe_lowt = on;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 92: whether Wave 92 low-T persistent MoE is enabled.
    #[must_use]
    pub const fn w92_pk_moe_lowt_enabled(&self) -> bool {
        self.w92_pk_moe_lowt
    }

    /// Wave 92: enable/disable MoE dotrun prefetch kernels (clears cached graphs/tapes).
    pub fn set_w92_moe_prefetch(&mut self, on: bool) {
        if self.w92_moe_prefetch != on {
            self.w92_moe_prefetch = on;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 92: whether Wave 92 MoE dotrun prefetch kernels are enabled.
    #[must_use]
    pub const fn w92_moe_prefetch_enabled(&self) -> bool {
        self.w92_moe_prefetch
    }

    /// Wave 92: zero-alloc variant of [`lm_head_topk_from_last_step`](Self::lm_head_topk_from_last_step),
    /// clearing and populating `out` without reallocating.
    pub fn lm_head_topk_from_last_step_into(
        &self,
        slot: usize,
        k: usize,
        out: &mut Vec<(u32, f32)>,
    ) {
        out.clear();
        let n = self.n_chunks;
        let vocab = self.vocab_size as i32;
        if n == 0 || k == 0 {
            return;
        }
        if self.host_topk_synced.get()
            && k <= 64
            && slot < self.last_lm_batch_t
            && slot < LM_TOPK_MAX_ROWS
        {
            let base = slot * 64;
            let logits = unsafe {
                std::slice::from_raw_parts(self.host_topk_logits.as_ptr().cast::<f32>().add(base), 64)
            };
            let ids = unsafe {
                std::slice::from_raw_parts(self.host_topk_ids.as_ptr().cast::<i32>().add(base), 64)
            };
            for (&logit, &id) in logits.iter().zip(ids.iter()) {
                if logit.is_nan() || id < 0 || id >= vocab {
                    continue;
                }
                out.push((id as u32, logit));
                if out.len() == k {
                    break;
                }
            }
            return;
        }
        let base = slot * n;
        let total = self.max_batch.max(1) * n;
        if base + n > total {
            return;
        }
        if !self.host_partials_synced.get() && self.last_lm_batch_t > 0 {
            if let Some(exact) = self.exact_scratch.as_ref() {
                let rows = self.last_lm_batch_t.min(self.max_batch);
                let bytes = rows * n * std::mem::size_of::<f32>();
                let sh = self.stream.handle();
                let logits_dev = self.arena.slice_device_ptr(&exact.lm_head_logits);
                let ids_dev = self.arena.slice_device_ptr(&exact.lm_head_ids);
                let logits_dst = unsafe { (*self.host_partial_logits.get()).as_mut_ptr() };
                let ids_dst = unsafe { (*self.host_partial_ids.get()).as_mut_ptr() };
                if self
                    .rt
                    .memcpy_dtoh_async(logits_dst, logits_dev as *const std::ffi::c_void, bytes, sh)
                    .is_ok()
                    && self
                        .rt
                        .memcpy_dtoh_async(ids_dst, ids_dev as *const std::ffi::c_void, bytes, sh)
                        .is_ok()
                    && self.stream.synchronize().is_ok()
                {
                    self.host_partials_synced.set(true);
                }
            }
        }
        let logits = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_logits.get()).as_ptr().cast::<f32>().add(base),
                n,
            )
        };
        let ids = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_ids.get()).as_ptr().cast::<i32>().add(base),
                n,
            )
        };
        for (&logit, &id) in logits.iter().zip(ids.iter()) {
            if logit.is_nan() || id < 0 || id >= vocab {
                continue;
            }
            if out.len() < k {
                out.push((id as u32, logit));
                if out.len() == k {
                    out.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            } else if logit > out[k - 1].1 {
                out[k - 1] = (id as u32, logit);
                let mut j = k - 1;
                while j > 0 && out[j].1 > out[j - 1].1 {
                    out.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        if out.len() < k {
            out.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }

    /// Wave 80: extract top-`k` `(token_id, logit)` candidates for slot `slot`
    /// from the host partial arrays already populated by the last trunk step
    /// (zero extra GPU work; used for non-greedy `temperature/top_p/top_k`
    /// sampling and exact Leviathan-Chen speculative verification).
    pub fn lm_head_topk_from_last_step(&self, slot: usize, k: usize) -> Vec<(u32, f32)> {
        let mut top = Vec::with_capacity(k);
        self.lm_head_topk_from_last_step_into(slot, k, &mut top);
        top
    }

    /// Wave 75D: enable/disable persistent single-launch MoE tail (`T <= 16`;
    /// clears cached exact-trunk graphs when toggled).
    pub fn set_pk_moe(&mut self, enabled: bool) {
        if self.pk_moe != enabled {
            self.pk_moe = enabled;
            self.invalidate_exact_caches();
        }
    }

    /// Wave 75D: whether `FERRITE_PK_MOE` is enabled.
    #[must_use]
    pub const fn pk_moe_enabled(&self) -> bool {
        self.pk_moe
    }

    /// Wave 69A: raw handle of the auxiliary HIP stream (if created).
    #[must_use]
    pub fn aux_stream_handle(&self) -> Option<*mut std::os::raw::c_void> {
        self.aux_stream.as_ref().map(|s| s.handle())
    }

    /// Wave 69A: if an async `restore_spec_state_seqs` is pending on
    /// `aux_stream`, enqueue `hipStreamWaitEvent(main_stream, restore_done_event)`
    /// so subsequent work on `main_stream` executes strictly after the restore.
    /// No-op when no restore is pending (e.g. skipped on full-accept).
    pub fn wait_spec_restore(&mut self) -> Result<(), RuntimeError> {
        if !self.restore_pending.load(Ordering::Acquire) {
            return Ok(());
        }
        if let Some(ev) = self.restore_done_event.as_ref() {
            self.rt
                .stream_wait_event(self.stream.handle(), ev.handle(), 0)?;
        }
        self.restore_pending.store(false, Ordering::Release);
        Ok(())
    }

    /// Wave 68A: mark the PLE table as already prefaulted in RAM so exact
    /// steps skip redundant per-step `MADV_WILLNEED` bursts.
    pub fn set_ple_prefaulted(&mut self, prefaulted: bool) {
        self.ple_prefaulted = prefaulted;
    }

    /// Wave 81: whether the PLE n-gram table is already prefaulted in host RAM.
    #[must_use]
    pub const fn ple_prefaulted(&self) -> bool {
        self.ple_prefaulted
    }

    /// Successful spec-restore graph captures (Wave 58A D1).
    pub fn spec_restore_captures(&self) -> u64 {
        self.spec_restore.as_ref().map_or(0, |sr| sr.captures)
    }

    /// Successful spec-restore `hipGraphLaunch` replays (Wave 58A D1).
    pub fn spec_restore_replays(&self) -> u64 {
        self.spec_restore.as_ref().map_or(0, |sr| sr.replays)
    }

    /// Successful exact-trunk `hipGraphLaunch` replay pairs (Wave 32B).
    pub const fn exact_hip_graph_replays(&self) -> u64 {
        self.exact_hip_graph_replays
    }

    /// Number of cached exact-trunk graph key entries (one Stage-0 + one
    /// Stage-1 executable per `(batch_tokens, batch_seqs, seq_slot, spec)`
    /// key; Wave 33A).
    pub fn exact_graph_count(&self) -> usize {
        self.exact_graphs.len()
    }

    /// Replay the recorded one-step tape for `batch_t` into `ring`
    /// (Wave 8 Slice B steady-state hook).
    ///
    /// Zero heap allocations after the ring exists: every recorded packet
    /// is published through [`AqlRingWriter::push`] (body first, one
    /// `Release` store of the `header|setup` word, doorbell last) with no
    /// per-packet host allocation. With no HSA ring attached the caller
    /// falls back cleanly to the HIP stream launch path — this method only
    /// ever touches the ring. Each successful replay increments
    /// [`Gfx1201LiveBackend::aql_tape_replays`]. Returns the number of
    /// packets replayed.
    pub fn replay_tape_into_ring(
        &mut self,
        batch_t: usize,
        ring: &mut AqlRingWriter,
        doorbell: &dyn Doorbell,
    ) -> Result<usize, RuntimeError> {
        let tape = self
            .tapes
            .get(&batch_t)
            .ok_or(RuntimeError::TapeNotRecorded { batch_t })?;
        let before = ring.write_index();
        tape.replay_into(ring, doorbell)?;
        let replayed = (ring.write_index() - before) as usize;
        self.aql_tape_replays += 1;
        Ok(replayed)
    }

    /// Stream every `VramResident` entry of `plan` into the frozen arena
    /// through the encoding-aware path [`stream_prepared_chunks`]: each
    /// tensor is repacked on the fly (`trellis.mad` u32 words, `w4nl64a8h`
    /// E4M3 planes, `i8a8h` / `bf16` / `f32` raw) inside the reused host
    /// staging buffer (one `Vec`, capacity preserved across tensors; every
    /// emitted chunk is <= 64 MiB) and each chunk crosses OCuLink as one
    /// `hipMemcpyHtoDAsync`.
    ///
    /// Wave 17 Slice B — the destination offsets come from
    /// [`compute_device_layout`] (the REPACKED stream sizes, 256 B aligned,
    /// zero overlap asserted here), never the plan's file-byte offsets: a
    /// repacked tensor's `device_bytes` can exceed its file `bytes` (the
    /// w4nl down experts grow when the per-row f32 scale plane becomes
    /// per-64-K E4M3), and [`stream_prepared_chunks`] itself errors when
    /// its staged bytes disagree with the [`DevicePlaneLayout`] the
    /// bindings were resolved against. The `CpuMmapOnly` PLE table never
    /// crosses the link; it stays in host RAM (ADR 0002). Returns the total
    /// device bytes uploaded.
    ///
    /// Ensure `repack_scratch` holds at least `need_bytes` and return its
    /// device pointer (temporarily unfreezing counters if needed; freed before
    /// `upload_weights` returns for zero extra steady-state VRAM).
    fn ensure_repack_scratch(
        &self,
        repack_scratch: &mut Option<ferrite_hal::hip_ffi::VramBuffer>,
        need_bytes: usize,
    ) -> Result<u64, EngineError> {
        if let Some(buf) = repack_scratch.as_ref()
            && buf.bytes() >= need_bytes
        {
            return Ok(buf.ptr() as u64);
        }
        if let Some(buf) = repack_scratch.take() {
            self.stream.synchronize().map_err(EngineError::Hal)?;
            drop(buf);
        }
        let was_frozen = self.rt.counters.is_frozen();
        if was_frozen {
            self.rt.counters.unfreeze();
        }
        let alloc_res = ferrite_hal::hip_ffi::VramBuffer::alloc(&self.rt, need_bytes);
        if was_frozen {
            self.rt.counters.freeze();
        }
        let buf = alloc_res.map_err(EngineError::Hal)?;
        let ptr = buf.ptr() as u64;
        *repack_scratch = Some(buf);
        Ok(ptr)
    }

    /// [`stream_prepared_chunks`]: ferrite_weights::stream_prepared_chunks
    /// [`DevicePlaneLayout`]: ferrite_weights::DevicePlaneLayout
    pub fn upload_weights(
        &mut self,
        rad: &RadContainer,
        plan: &WeightUploadPlan,
    ) -> Result<u64, EngineError> {
        let (entries, _total) = compute_device_layout(rad, plan)
            .map_err(|e| EngineError::Backend(format!("device layout: {e}")))?;
        let arena_end = self.arena.base_ptr() + self.arena_capacity as u64;
        let mut by_entry: HashMap<usize, &ferrite_weights::WeightPlacement> = HashMap::new();
        for p in plan.placements.iter().filter(|p| p.tier == MappingTier::VramResident) {
            by_entry.insert(p.entry_idx, p);
        }
        // One reused staging Vec for prepare_tensor_for_device + a reusable
        // 16 MiB PinnedHost ring buffer so HIP avoids synchronous pageable
        // bounce copies over OCuLink (falling back to pageable Vec only when
        // PinnedHost allocation fails).
        struct PinnedStagingRing<'a> {
            pin: PinnedHost,
            stream: &'a HipStreamGuard,
            off: usize,
            in_flight: bool,
        }
        impl Drop for PinnedStagingRing<'_> {
            fn drop(&mut self) {
                if self.in_flight && self.stream.synchronize().is_err() {
                    self.pin.mark_faulted();
                }
            }
        }
        let max_entry_bytes = entries
            .iter()
            .map(|e| e.layout.device_bytes as usize)
            .max()
            .unwrap_or(0);
        let pinned_cap = max_entry_bytes.clamp(64 * 1024, 16 * 1024 * 1024);
        let mut pinned_ring = PinnedHost::alloc(&self.rt, pinned_cap).ok().map(|pin| {
            PinnedStagingRing {
                pin,
                stream: &self.stream,
                off: 0,
                in_flight: false,
            }
        });
        let mut staging: Vec<u8> = Vec::new();
        let mut uploaded = 0u64;
        let mut prev_end = 0u64;
        // Wave 65B: lazy reusable tiny GPU scratch buffer (1 MiB, freed
        // before returning — zero extra steady-state VRAM) for in-place
        // 1024-byte unit-tile repack of TrellisU4 MoE expert `codes` planes.
        let mut repack_scratch: Option<ferrite_hal::hip_ffi::VramBuffer> = None;
        for entry in &entries {
            // Zero-overlap assertion on the device layout (belt and braces
            // over compute_device_layout's cursor walk).
            if entry.device_offset < prev_end {
                return Err(EngineError::Backend(format!(
                    "device layout overlap at entry {}: offset {} < previous end {prev_end}",
                    entry.entry_idx, entry.device_offset
                )));
            }
            prev_end = entry.device_offset + entry.layout.device_bytes;
            let placement = by_entry.get(&entry.entry_idx).ok_or_else(|| {
                EngineError::Backend(format!(
                    "device layout entry {} missing from the plan",
                    entry.entry_idx
                ))
            })?;
            let dst_base = self.arena.base_ptr() + self.weight_region + entry.device_offset;
            if dst_base + entry.layout.device_bytes > arena_end {
                return Err(EngineError::Backend(format!(
                    "repacked stream for {} exceeds the frozen arena by {} B",
                    placement.name,
                    dst_base + entry.layout.device_bytes - arena_end
                )));
            }
            let mut written = 0u64;
            let mut first_err: Option<ferrite_hal::HalError> = None;
            {
                let rt = &self.rt;
                let stream = self.stream.handle();
                let emit = |chunk: &[u8]| {
                    if first_err.is_some() {
                        return;
                    }
                    if let Some(ring) = pinned_ring.as_mut() {
                        let cap = ring.pin.bytes();
                        for sub in chunk.chunks(cap) {
                            if ring.off + sub.len() > cap {
                                if ring.in_flight {
                                    if let Err(e) = ring.stream.synchronize() {
                                        first_err = Some(e);
                                        return;
                                    }
                                    ring.in_flight = false;
                                }
                                ring.off = 0;
                            }
                            ring.pin.as_mut_bytes()[ring.off..ring.off + sub.len()]
                                .copy_from_slice(sub);
                            let src = unsafe {
                                ring.pin
                                    .as_ptr()
                                    .cast::<u8>()
                                    .add(ring.off)
                                    .cast::<std::ffi::c_void>()
                            };
                            match rt.memcpy_htod_async(
                                (dst_base + written) as *mut std::ffi::c_void,
                                src,
                                sub.len(),
                                stream,
                            ) {
                                Ok(()) => {
                                    ring.off += sub.len();
                                    ring.in_flight = true;
                                    written += sub.len() as u64;
                                }
                                Err(e) => {
                                    first_err = Some(e);
                                    return;
                                }
                            }
                        }
                    } else {
                        match rt.memcpy_htod_async(
                            (dst_base + written) as *mut std::ffi::c_void,
                            chunk.as_ptr() as *const std::ffi::c_void,
                            chunk.len(),
                            stream,
                        ) {
                            Ok(()) => written += chunk.len() as u64,
                            Err(e) => first_err = Some(e),
                        }
                    }
                };
                stream_prepared_chunks(rad, placement, &mut staging, emit)
                    .map_err(|e| EngineError::Backend(format!("{}: {e}", placement.name)))?;
            }
            if let Some(e) = first_err {
                return Err(EngineError::Hal(e));
            }
            if written != entry.layout.device_bytes {
                return Err(EngineError::Backend(format!(
                    "{}: streamed {written} B != layout device_bytes {}",
                    placement.name, entry.layout.device_bytes
                )));
            }
            // In-place unit-tile repack for MoE routed-expert TrellisU4 codes.
            if (placement.name.contains(".ffn_gate_up_exps.")
                || placement.name.contains(".ffn_down_exps."))
                && let Some(codes_bytes) = entry.layout.scales_offset
            {
                let rad_e = rad.entry_raw(entry.entry_idx);
                let enc = rad.encoding_raw(rad_e.enc);
                let scheme = ferrite_weights::encoding_scheme(&enc);
                if (scheme == "trellis.mad" || scheme == "trellis") && rad_e.rank >= 2 {
                    let out_dim = rad_e.shape[0] as u32;
                    let k_dim = rad_e.shape[1] as u32;
                    if out_dim > 0
                        && k_dim > 0
                        && out_dim % 16 == 0
                        && k_dim % 128 == 0
                        && (out_dim as u64) * (k_dim as u64) / 2 == codes_bytes
                    {
                        let f_repack = self
                            .kernels
                            .kernel("ferrite_w65_repack_trellis_u4_unit")?;
                        let scratch_ptr = self.ensure_repack_scratch(
                            &mut repack_scratch,
                            (codes_bytes as usize).max(1_048_576),
                        )?;
                        let n_units = (out_dim / 16) * (k_dim / 128);
                        let mut ra = KernelArgs::new();
                        ra.push(dst_base)
                            .push(scratch_ptr)
                            .push(1u32)
                            .push(out_dim)
                            .push(k_dim)
                            .push(codes_bytes)
                            .push(codes_bytes);
                        ferrite_hal::hip_ffi::launch_kernel(
                            f_repack,
                            [n_units.div_ceil(4), 1, 1],
                            [128, 1, 1],
                            0,
                            self.stream.handle(),
                            &mut ra,
                        )
                        .map_err(EngineError::Hal)?;
                        self.rt
                            .memcpy_dtod_async(
                                dst_base as *mut std::ffi::c_void,
                                scratch_ptr as *const std::ffi::c_void,
                                codes_bytes as usize,
                                self.stream.handle(),
                            )
                            .map_err(EngineError::Hal)?;
                    }
                }
            } else if !placement.name.starts_with("dflash.")
                && (placement.name.contains(".ssm_inz.")
                    || placement.name.contains(".ssm_in.")
                    || placement.name.contains(".attn_qg.")
                    || placement.name.contains(".attn_q."))
                && entry.layout.encoding_kind == ferrite_weights::EncodingKind::TrellisU5
            {
                // Wave 67A: in-place 1280-byte unit-tile repack for TrellisU5
                // `ssm_inz` and `attn_qg` codes planes.
                let rad_e = rad.entry_raw(entry.entry_idx);
                let codes_bytes = entry.layout.codes_bytes;
                if rad_e.rank >= 2 {
                    let out_dim = rad_e.shape[0] as u32;
                    let k_dim = rad_e.shape[1] as u32;
                    if out_dim > 0
                        && k_dim > 0
                        && out_dim % 16 == 0
                        && k_dim % 128 == 0
                        && (out_dim as u64) * (k_dim as u64) * 5 / 8 == codes_bytes
                    {
                        let codes_ptr = dst_base + entry.layout.codes_offset;
                        let f_repack = self
                            .kernels
                            .kernel("ferrite_w66_repack_trellis_u5_unit")?;
                        let scratch_ptr = self.ensure_repack_scratch(
                            &mut repack_scratch,
                            (codes_bytes as usize).max(1_048_576),
                        )?;
                        let n_units = (out_dim / 16) * (k_dim / 128);
                        let mut ra = KernelArgs::new();
                        ra.push(codes_ptr)
                            .push(scratch_ptr)
                            .push(out_dim)
                            .push(k_dim);
                        ferrite_hal::hip_ffi::launch_kernel(
                            f_repack,
                            [n_units.div_ceil(4), 1, 1],
                            [128, 1, 1],
                            0,
                            self.stream.handle(),
                            &mut ra,
                        )
                        .map_err(EngineError::Hal)?;
                        self.rt
                            .memcpy_dtod_async(
                                codes_ptr as *mut std::ffi::c_void,
                                scratch_ptr as *const std::ffi::c_void,
                                codes_bytes as usize,
                                self.stream.handle(),
                            )
                            .map_err(EngineError::Hal)?;
                    }
                }
            } else if placement.name == "output.weight"
                && entry.layout.encoding_kind == ferrite_weights::EncodingKind::AffineI8Bf16
                && let Some(exact) = self.exact_scratch.as_ref()
            {
                // Wave 75B/76A: the load-time i8 -> 4+4 nibble-plane repack
                // of the LM head (ferrite_repack_i8_to_bitplanes). The plane
                // region is the frozen lm_head_i8p_bitplanes carve (the
                // nibble split preserves the byte count: hidden / 2 +
                // hidden / 2 = hidden bytes per row); the ORIGINAL i8 plane
                // stays resident — the exact pass scores survivors from it
                // verbatim. One launch, no dtod copy-back.
                let rad_e = rad.entry_raw(entry.entry_idx);
                if rad_e.rank >= 2 {
                    let out_dim = rad_e.shape[0] as u32;
                    let k_dim = rad_e.shape[1] as u32;
                    let codes_bytes = entry.layout.codes_bytes;
                    if out_dim > 0
                        && k_dim > 0
                        && k_dim % 512 == 0
                        && (out_dim as u64) * (k_dim as u64) == codes_bytes
                    {
                        let codes_ptr = dst_base + entry.layout.codes_offset;
                        let planes_ptr =
                            self.arena.slice_device_ptr(&exact.lm_head_i8p_bitplanes);
                        let f_repack = self
                            .kernels
                            .kernel("ferrite_repack_i8_to_bitplanes")?;
                        let mut ra = KernelArgs::new();
                        ra.push(codes_ptr).push(planes_ptr).push(k_dim).push(out_dim);
                        ferrite_hal::hip_ffi::launch_kernel(
                            f_repack,
                            [out_dim.div_ceil(8), 1, 1],
                            [256, 1, 1],
                            0,
                            self.stream.handle(),
                            &mut ra,
                        )
                        .map_err(EngineError::Hal)?;
                    }
                }
            }
            uploaded += written;
        }
        if let Some(buf) = repack_scratch.take() {
            self.stream.synchronize().map_err(EngineError::Hal)?;
            if let Some(ring) = pinned_ring.as_mut() {
                ring.in_flight = false;
            }
            drop(buf);
        }
        if let Some(mut ring) = pinned_ring.take() {
            if ring.in_flight {
                ring.stream.synchronize().map_err(EngineError::Hal)?;
                ring.in_flight = false;
            }
        }
        Ok(uploaded)
    }

    /// Wave 9 Slice C — H2D injection of the input token embeddings into
    /// the frozen scratch arena's Hyper-Connection residual plane
    /// (`hc_stream_4x2048`, `[T, hc_count, hidden]` BF16).
    ///
    /// Each active token's `hidden_size` BF16 embedding row is staged into
    /// the pre-allocated [`Gfx1201LiveBackend::host_embed_staging`] buffer
    /// (branch 0 = embedding, branches 1..`hc_count` zeroed — the Qwen4
    /// Hyper-Connections initialization) and crosses OCuLink in ONE
    /// `hipMemcpyHtoDAsync` of `n * hc_count * hidden_size * 2` bytes.
    /// Steady state allocates nothing: the staging buffer and the target
    /// slice are startup carves.
    pub fn inject_token_embeddings_h2d(
        &mut self,
        token_embeddings_bf16: &[&[u16]],
    ) -> Result<(), RuntimeError> {
        let n = token_embeddings_bf16.len();
        if n > self.max_batch {
            return Err(RuntimeError::BatchTooLarge { batch: n, max_batch: self.max_batch });
        }
        let (hc, hidden) = (self.hc_count, self.hidden_size);
        let row_words = hc * hidden;
        for (i, emb) in token_embeddings_bf16.iter().enumerate() {
            if emb.len() != hidden {
                return Err(RuntimeError::EmbedWidthMismatch {
                    index: i,
                    got: emb.len(),
                    expected: hidden,
                });
            }
            let bytes = self.host_embed_staging.as_mut_bytes();
            let words: &mut [u16] = unsafe {
                std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u16>(), bytes.len() / 2)
            };
            let row = &mut words[i * row_words..(i + 1) * row_words];
            row.fill(0);
            row[..hidden].copy_from_slice(emb);
        }
        let bytes = n * row_words * std::mem::size_of::<u16>();
        let dst = {
            let scratch = self.scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            self.arena.slice_device_ptr(&scratch.hc_stream_4x2048)
        };
        self.rt.memcpy_htod_async(
            dst as *mut std::ffi::c_void,
            self.host_embed_staging.as_ptr().cast::<std::ffi::c_void>(),
            bytes,
            self.stream.handle(),
        )?;
        Ok(())
    }

    /// Wave 9 Slice C — read back ONLY the LM head stage-1 partials
    /// (`batch_tokens * n_chunks * 4` bytes each for `lm_head_logits` and
    /// `lm_head_ids` at their exact [`ActivationScratchLayout`] offsets —
    /// ~62 KiB per token, not the 969 KiB full logits row), synchronize
    /// the stream, and run [`reduce_lm_head_partials`] per token. Returns
    /// the exact `(token_id, max_logit)` per sequence in row order.
    pub fn readback_argmax_tokens(
        &mut self,
        batch_tokens: usize,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        if batch_tokens == 0 || batch_tokens > self.max_batch {
            return Err(RuntimeError::BatchTooLarge {
                batch: batch_tokens,
                max_batch: self.max_batch,
            });
        }
        let (logits_dev, ids_dev) = {
            let scratch = self.scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&scratch.lm_head_logits),
                self.arena.slice_device_ptr(&scratch.lm_head_ids),
            )
        };
        let bytes = batch_tokens * self.n_chunks * std::mem::size_of::<f32>();
        let logits_dst = unsafe { (*self.host_partial_logits.get()).as_mut_ptr() };
        let ids_dst = unsafe { (*self.host_partial_ids.get()).as_mut_ptr() };
        self.rt.memcpy_dtoh_async(
            logits_dst.cast::<std::ffi::c_void>(),
            logits_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.rt.memcpy_dtoh_async(
            ids_dst.cast::<std::ffi::c_void>(),
            ids_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.stream.synchronize()?;
        if let Some(sr) = self.spec_restore.as_mut() {
            sr.inflight = false;
        }
        self.host_partials_synced.set(true);
        self.host_topk_synced.set(false);
        self.last_lm_batch_t = batch_tokens;
        let n = self.n_chunks;
        let vocab = self.vocab_size;
        let logits = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_logits.get()).as_ptr().cast::<f32>(),
                batch_tokens * n,
            )
        };
        let ids = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_ids.get()).as_ptr().cast::<i32>(),
                batch_tokens * n,
            )
        };
        (0..batch_tokens)
            .map(|i| {
                reduce_lm_head_partials(
                    &logits[i * n..(i + 1) * n],
                    &ids[i * n..(i + 1) * n],
                    vocab,
                )
            })
            .collect()
    }

    /// Wave 9 Slice C — the closed-loop single-step GPU decode: inject the
    /// input token embeddings H2D, run one full decode step
    /// (`execute_step`: 212 launches with the [`select_decode_options`]
    /// selection — `r9700_batched_m16` from 4 tokens up, `r9700_fast`
    /// below), then read back the LM head
    /// stage-1 partials and reduce them on the host. Returns the exact
    /// `(token_id, max_logit)` per sequence.
    pub fn execute_decode_step_with_embeddings(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let plan = DecodeGraphPlan::compile_with_options(
            &Qwen4ModelConfig::qwen4_35b_a3b(),
            // Wave 14 Slice C: batch >= 4 routes the M=16 grouped MoE
            // pair; smaller batches keep the per-slot r9700_fast pair.
            select_decode_options(token_embeddings_bf16.len()),
        );
        self.run_closed_loop_step(step_ctrl, token_embeddings_bf16, &plan)
    }

    /// Wave 16 Slice A — the closed-loop single-step decode over the
    /// COMPLETE 40-layer trunk graph: embed H2D -> the
    /// [`DecodeGraphPlan::compile_full_trunk`] tape (533 steps with the
    /// pinned DFlash2 block: every GDN/QSA projection, both HC write-backs,
    /// the shared expert and `FinalNorm`, with the same
    /// [`select_decode_options`] MoE/LM-head kernel selection) -> partial
    /// D2H -> stage-2 reduce. Same zero-steady-state-allocation contract as
    /// [`Gfx1201LiveBackend::execute_decode_step_with_embeddings`]; that
    /// lean-tape entry point stays untouched for existing callers.
    pub fn execute_full_trunk_step_with_embeddings(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let plan = DecodeGraphPlan::compile_full_trunk(
            &Qwen4ModelConfig::qwen4_35b_a3b(),
            select_decode_options(token_embeddings_bf16.len()),
        );
        self.run_closed_loop_step(step_ctrl, token_embeddings_bf16, &plan)
    }

    /// Shared closed-loop body: inject embeddings H2D, dispatch `plan`
    /// with one decode row per active token, read back and reduce the LM
    /// head stage-1 partials.
    fn run_closed_loop_step(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        plan: &DecodeGraphPlan,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        self.inject_token_embeddings_h2d(token_embeddings_bf16)?;
        // One decode row per active token; `execute_step` re-derives the
        // batch fields of the control block from this batch and keeps the
        // caller's kernel-owned fields (`draft_window`, parity, ...).
        let batch = StepBatch {
            decode: (0..batch_tokens)
                .map(|i| crate::scheduler::DecodeRow {
                    req: crate::scheduler::RequestId(i as u64),
                    seq: i as u32,
                })
                .collect(),
            prefill: vec![],
            t_tokens: batch_tokens,
        };
        self.control_host = step_ctrl;
        self.execute_step(&batch, plan, &[])
            .map_err(|e| match e {
                EngineError::Hal(h) => RuntimeError::Hal(h),
                other => RuntimeError::Backend(other.to_string()),
            })?;
        self.readback_argmax_tokens(batch_tokens)
    }

    /// The exact-trunk planes (Wave 24B; `None` without
    /// [`Gfx1201LiveBackend::new_with_bindings_exact`]).
    pub const fn exact_scratch(&self) -> &Option<ExactScratchLayout> {
        &self.exact_scratch
    }

    /// Wave 29A — the lockstep batched-decode sequence count (1 = chain).
    pub const fn batch_seqs(&self) -> usize {
        self.batch_seqs
    }

    /// Wave 29A — the chain-mode prefill state slot: one chain prefill
    /// per lockstep sequence writes its OWN GDN state / conv history /
    /// QSA KV pool / PLE conv history slot before the batched decode
    /// switch. `slot` must satisfy `slot < exact_scratch.n_seqs`.
    pub fn set_seq_slot(&mut self, slot: u32) -> Result<(), RuntimeError> {
        let carved = self
            .exact_scratch
            .as_ref()
            .map(|e| e.n_seqs)
            .unwrap_or(1);
        if (slot as usize) >= carved {
            return Err(RuntimeError::Backend(format!(
                "seq_slot {slot} outside the carved per-seq range 0..{}",
                carved - 1
            )));
        }
        self.seq_slot = slot;
        if self.paged_qsa_mode {
            self.active_slots[0] = slot;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — whether this backend uses the shared dynamic paged
    /// QSA KV pool (`ns_qsa = 1` + `qsa_page_table_dev`).
    #[must_use]
    pub const fn is_paged_qsa(&self) -> bool {
        self.paged_qsa_mode
    }

    /// Wave 97 / v0.2 — physical page capacity of the shared QSA KV pool
    /// (`0` if exact scratch is not carved).
    #[must_use]
    pub fn qsa_pool_pages(&self) -> usize {
        self.exact_scratch
            .as_ref()
            .map_or(0, |e| e.qsa_pool_pages)
    }

    /// Wave 97 / v0.2 — currently active physical slot IDs (`len == batch_seqs.clamp(1, 4)`).
    #[must_use]
    pub fn active_slots(&self) -> &[u32] {
        let c = self.batch_seqs.clamp(1, 4);
        &self.active_slots[..c]
    }

    /// Wave 97 / v0.2 — bind the compacted active physical slot list (`1..=min(n_seqs, 4)`)
    /// for the next continuous-batching step or single-slot prefill chunk.
    /// Validates bounds and distinctness, updates `batch_seqs`, `seq_slot = slots[0]`,
    /// and `active_slots[..slots.len()]`, and invalidates any prestaged step inputs.
    pub fn set_active_slots(&mut self, slots: &[u32]) -> Result<(), RuntimeError> {
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let carved = exact.n_seqs.max(1);
        let max_c = carved.min(4);
        if slots.is_empty() || slots.len() > max_c {
            return Err(RuntimeError::Backend(format!(
                "set_active_slots: len {} outside 1..={max_c} (carved n_seqs={carved})",
                slots.len()
            )));
        }
        if slots.len() > self.max_batch {
            return Err(RuntimeError::BatchTooLarge {
                batch: slots.len(),
                max_batch: self.max_batch,
            });
        }
        let mut seen_mask = 0u32;
        for &s in slots {
            if (s as usize) >= carved {
                return Err(RuntimeError::Backend(format!(
                    "set_active_slots: slot {s} outside carved range 0..{}",
                    carved - 1
                )));
            }
            let bit = 1u32 << s;
            if (seen_mask & bit) != 0 {
                return Err(RuntimeError::Backend(format!(
                    "set_active_slots: duplicate slot {s} in {slots:?}"
                )));
            }
            seen_mask |= bit;
        }
        self.batch_seqs = slots.len();
        self.seq_slot = slots[0];
        for (i, &s) in slots.iter().enumerate() {
            self.active_slots[i] = s;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — upload a prefix of logical-to-physical QSA page-table
    /// entries for physical `slot` into `qsa_page_table_dev`. Uses a startup
    /// pinned host mirror so async H2D on `self.stream` never reads from the
    /// caller's stack slice and avoids host synchronization stalls.
    pub fn upload_page_table_slot(
        &mut self,
        slot: usize,
        pages: &[u32],
    ) -> Result<(), RuntimeError> {
        if !self.paged_qsa_mode {
            return Err(RuntimeError::Backend(
                "upload_page_table_slot requires new_with_bindings_exact_paged".to_owned(),
            ));
        }
        let (pt_dev, carved, pool_pages) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.qsa_page_table_dev),
                exact.n_seqs.max(1),
                exact.qsa_pool_pages,
            )
        };
        if slot >= carved {
            return Err(RuntimeError::Backend(format!(
                "upload_page_table_slot: slot {slot} outside 0..{}",
                carved - 1
            )));
        }
        if pages.len() > pool_pages {
            return Err(RuntimeError::Backend(format!(
                "upload_page_table_slot: {} pages exceeds pool_pages {pool_pages}",
                pages.len()
            )));
        }
        if pages.is_empty() {
            return Ok(());
        }
        for (logical, &phys) in pages.iter().enumerate() {
            if phys != u32::MAX && (phys as usize) >= pool_pages {
                return Err(RuntimeError::Backend(format!(
                    "upload_page_table_slot: logical {logical} phys page {phys} >= pool_pages {pool_pages}"
                )));
            }
        }
        self.host_page_tables[slot][..pages.len()].copy_from_slice(pages);
        let bytes = pages.len() * std::mem::size_of::<u32>();
        let dev_off = (slot * pool_pages * std::mem::size_of::<u32>()) as u64;
        let sh = self.stream.handle();
        if let Some(pin) = self.host_pt_staging.as_mut() {
            let host_off = slot * pool_pages * std::mem::size_of::<u32>();
            let dst_slice = &mut pin.as_mut_bytes()[host_off..host_off + bytes];
            dst_slice.copy_from_slice(bytes_of(pages));
            let src_ptr = unsafe { pin.as_ptr().cast::<u8>().add(host_off) };
            self.rt.memcpy_htod_async(
                (pt_dev + dev_off) as *mut std::ffi::c_void,
                src_ptr.cast::<std::ffi::c_void>(),
                bytes,
                sh,
            )?;
        } else {
            self.rt.memcpy_htod_async(
                (pt_dev + dev_off) as *mut std::ffi::c_void,
                self.host_page_tables[slot].as_ptr().cast::<std::ffi::c_void>(),
                bytes,
                sh,
            )?;
            self.rt.stream_synchronize(sh)?;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — apply incremental `(logical_page, phys_page)` page-table
    /// updates for physical `slot`, coalescing contiguous logical ranges into
    /// minimal async H2D transfers into `qsa_page_table_dev`.
    pub fn update_page_table_entries(
        &mut self,
        slot: usize,
        updates: &[(usize, u32)],
    ) -> Result<(), RuntimeError> {
        if !self.paged_qsa_mode {
            return Err(RuntimeError::Backend(
                "update_page_table_entries requires new_with_bindings_exact_paged".to_owned(),
            ));
        }
        let (pt_dev, carved, pool_pages) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.qsa_page_table_dev),
                exact.n_seqs.max(1),
                exact.qsa_pool_pages,
            )
        };
        if slot >= carved {
            return Err(RuntimeError::Backend(format!(
                "update_page_table_entries: slot {slot} outside 0..{}",
                carved - 1
            )));
        }
        if updates.is_empty() {
            return Ok(());
        }
        for &(logical, phys) in updates {
            if logical >= pool_pages {
                return Err(RuntimeError::Backend(format!(
                    "update_page_table_entries: logical page {logical} >= pool_pages {pool_pages}"
                )));
            }
            if phys != u32::MAX && (phys as usize) >= pool_pages {
                return Err(RuntimeError::Backend(format!(
                    "update_page_table_entries: phys page {phys} >= pool_pages {pool_pages}"
                )));
            }
        }
        let mut logical_indices = Vec::with_capacity(updates.len());
        for &(logical, phys) in updates {
            self.host_page_tables[slot][logical] = phys;
            if let Some(pin) = self.host_pt_staging.as_mut() {
                let off = (slot * pool_pages + logical) * std::mem::size_of::<u32>();
                pin.as_mut_bytes()[off..off + 4].copy_from_slice(&phys.to_le_bytes());
            }
            logical_indices.push(logical);
        }
        let runs = coalesce_contiguous_indices(&mut logical_indices);
        let sh = self.stream.handle();
        let mut need_sync = false;
        for (start, len) in runs {
            let bytes = len * std::mem::size_of::<u32>();
            let elem_off = slot * pool_pages + start;
            let byte_off = elem_off * std::mem::size_of::<u32>();
            if let Some(pin) = self.host_pt_staging.as_ref() {
                let src_ptr = unsafe { pin.as_ptr().cast::<u8>().add(byte_off) };
                self.rt.memcpy_htod_async(
                    (pt_dev + byte_off as u64) as *mut std::ffi::c_void,
                    src_ptr.cast::<std::ffi::c_void>(),
                    bytes,
                    sh,
                )?;
            } else {
                let src_ptr = self.host_page_tables[slot][start..start + len].as_ptr();
                self.rt.memcpy_htod_async(
                    (pt_dev + byte_off as u64) as *mut std::ffi::c_void,
                    src_ptr.cast::<std::ffi::c_void>(),
                    bytes,
                    sh,
                )?;
                need_sync = true;
            }
        }
        if need_sync {
            self.rt.stream_synchronize(sh)?;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 29A — switch the exact dispatch into per-seq replication
    /// mode: every [`is_exact_per_seq_phase`] launch replicates `n` times
    /// with the per-seq state slot offsets, and the runner pushes the
    /// control block with `batch_tokens = 1`. `n` must satisfy
    /// `1 <= n <= exact_scratch.n_seqs` (the carve sized the per-seq
    /// state slots) and `n <= max_batch` (the row planes).
    pub fn set_batch_seqs(&mut self, n: usize) -> Result<(), RuntimeError> {
        let carved = self
            .exact_scratch
            .as_ref()
            .map(|e| e.n_seqs)
            .unwrap_or(1);
        if n < 1 || n > carved {
            return Err(RuntimeError::Backend(format!(
                "batch_seqs {n} outside the carved per-seq range 1..={carved}"
            )));
        }
        if n > self.max_batch {
            return Err(RuntimeError::BatchTooLarge { batch: n, max_batch: self.max_batch });
        }
        self.batch_seqs = n;
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 46A: reset EVERY piece of per-sequence decode state for a
    /// fresh generation (the `--warmup-runs` seam) WITHOUT invalidating
    /// the captured hipGraphs (the graphs read these device planes and
    /// the fixed staging slots; zeroing buffers and host mode flags never
    /// changes a graph's contents):
    /// * zero the persistent state planes for ALL carved seq slots
    ///   (0..n_seqs, which covers 1..=batch_seqs): the GDN recurrent
    ///   state, the GDN conv histories and the PLE conv histories;
    /// * restore the host-side decode mode to the cold-start defaults:
    ///   `batch_seqs = 1` (chain mode) and `seq_slot = 0`. A leaked
    ///   `batch_seqs = C` made the NEXT run's chain prefill launch the
    ///   multiseq tape under new graph keys with per-seq indexing (the
    ///   Wave 46A warm-up C=4 divergence: step 1 committed [1,1,1,1]).
    /// * the exact-path QSA KV page tables and per-token selected-page
    ///   counts (`qsa_slot_to_page`, `qsa_num_sel_pages`,
    ///   `qsa_selected_pages`) are staged from the positions on EVERY
    ///   trunk launch and the page pools are position-indexed: the next
    ///   prefill rewrites every page it attends, so nothing persistent
    ///   exists to reset there.
    pub fn reset_all_decode_state(&mut self, batch_seqs: usize) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let carved = exact.n_seqs.max(1);
        if batch_seqs < 1 || batch_seqs > carved {
            return Err(RuntimeError::Backend(format!(
                "reset_all_decode_state: batch_seqs {batch_seqs} outside the carved per-seq range 1..={carved}"
            )));
        }
        let sh = self.stream.handle();
        if self.rt.has_memset_async() {
            // Wave 83: GPU-speed VRAM memset (640 GB/s -> ~0.1 ms instead of
            // 18 ms of OCuLink zero-H2D + sync). Strictly ordered on `self.stream`
            // ahead of the next trunk launch.
            for plane in [
                &exact.gdn_state_all,
                &exact.gdn_conv_state_all,
                &exact.ple_conv_hist_bf16,
                &exact.qsa_idx_tail_k_all,
            ] {
                let base = self.arena.slice_device_ptr(plane);
                self.rt
                    .memset_async(base as *mut std::os::raw::c_void, 0, plane.byte_len, sh)
                    .map_err(|e| RuntimeError::Backend(format!("reset memset: {e}")))?;
            }
        } else {
            let zero_chunk = vec![0u8; 4 * 1024 * 1024];
            for plane in [
                &exact.gdn_state_all,
                &exact.gdn_conv_state_all,
                &exact.ple_conv_hist_bf16,
                &exact.qsa_idx_tail_k_all,
            ] {
                let base = self.arena.slice_device_ptr(plane);
                let mut off = 0usize;
                while off < plane.byte_len {
                    let n = (plane.byte_len - off).min(zero_chunk.len());
                    self.rt
                        .memcpy_htod_async(
                            (base + off as u64) as *mut std::os::raw::c_void,
                            zero_chunk.as_ptr() as *const std::os::raw::c_void,
                            n,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("reset zero: {e}")))?;
                    off += n;
                }
            }
            // The zero buffer is a pageable host temporary: the copies must
            // complete before this function returns.
            self.rt.stream_synchronize(sh)?;
        }
        self.seq_slot = 0;
        self.batch_seqs = 1;
        self.active_slots = [0, 1, 2, 3];
        self.gdn_src_slots = [-1; 4];
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — reset persistent recurrent & indexer tail state for a
    /// SINGLE physical slot `slot` without disturbing any sibling slot or
    /// cached graphs/tapes:
    /// * zeroes `gdn_state_all[0..n_gdn][slot]`
    /// * zeroes `gdn_conv_state_all[0..n_gdn][slot]`
    /// * zeroes `ple_conv_hist_bf16[slot]`
    /// * zeroes `qsa_idx_tail_k_all[0..n_qsa][slot]`
    /// * resets ONLY `gdn_src_slots[slot] = -1` and clears prestaged inputs.
    pub fn reset_decode_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let (
            carved_ns,
            gdn_state_base,
            gdn_conv_base,
            ple_hist_base,
            tail_k_base,
        ) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            let carved = exact.n_seqs.max(1);
            if slot >= carved {
                return Err(RuntimeError::Backend(format!(
                    "reset_decode_slot: slot {slot} outside carved range 0..{}",
                    carved - 1
                )));
            }
            (
                carved as u64,
                self.arena.slice_device_ptr(&exact.gdn_state_all),
                self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
                self.arena.slice_device_ptr(&exact.qsa_idx_tail_k_all),
            )
        };
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count() as u64;
        let gdn_state_slot_bytes = (self.gdn_n_v_heads as usize) * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * (off.conv_ch as usize) * 2;
        let ple_hist_slot_bytes = ple_exact::PLE_HIST * PLE_HN * 2;
        let tail_k_slot_bytes = 16 * 128 * 2;
        let slot_u64 = slot as u64;
        let sh = self.stream.handle();

        if self.rt.has_memset_async() {
            for gi in 0..n_gdn {
                let s_off = (gi * carved_ns + slot_u64) * gdn_state_slot_bytes as u64;
                self.rt
                    .memset_async(
                        (gdn_state_base + s_off) as *mut std::os::raw::c_void,
                        0,
                        gdn_state_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot gdn_state: {e}")))?;
                let c_off = (gi * carved_ns + slot_u64) * gdn_conv_slot_bytes as u64;
                self.rt
                    .memset_async(
                        (gdn_conv_base + c_off) as *mut std::os::raw::c_void,
                        0,
                        gdn_conv_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot gdn_conv: {e}")))?;
            }
            let p_off = slot_u64 * ple_hist_slot_bytes as u64;
            self.rt
                .memset_async(
                    (ple_hist_base + p_off) as *mut std::os::raw::c_void,
                    0,
                    ple_hist_slot_bytes,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot ple_hist: {e}")))?;
            for qi in 0..n_qsa {
                let t_off = (qi * carved_ns + slot_u64) * tail_k_slot_bytes as u64;
                self.rt
                    .memset_async(
                        (tail_k_base + t_off) as *mut std::os::raw::c_void,
                        0,
                        tail_k_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot tail_k: {e}")))?;
            }
        } else {
            let max_span = gdn_state_slot_bytes
                .max(gdn_conv_slot_bytes)
                .max(ple_hist_slot_bytes)
                .max(tail_k_slot_bytes);
            let zero_buf = vec![0u8; max_span];
            for gi in 0..n_gdn {
                let s_off = (gi * carved_ns + slot_u64) * gdn_state_slot_bytes as u64;
                self.rt
                    .memcpy_htod_async(
                        (gdn_state_base + s_off) as *mut std::os::raw::c_void,
                        zero_buf.as_ptr().cast::<std::os::raw::c_void>(),
                        gdn_state_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot gdn_state: {e}")))?;
                let c_off = (gi * carved_ns + slot_u64) * gdn_conv_slot_bytes as u64;
                self.rt
                    .memcpy_htod_async(
                        (gdn_conv_base + c_off) as *mut std::os::raw::c_void,
                        zero_buf.as_ptr().cast::<std::os::raw::c_void>(),
                        gdn_conv_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot gdn_conv: {e}")))?;
            }
            let p_off = slot_u64 * ple_hist_slot_bytes as u64;
            self.rt
                .memcpy_htod_async(
                    (ple_hist_base + p_off) as *mut std::os::raw::c_void,
                    zero_buf.as_ptr().cast::<std::os::raw::c_void>(),
                    ple_hist_slot_bytes,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot ple_hist: {e}")))?;
            for qi in 0..n_qsa {
                let t_off = (qi * carved_ns + slot_u64) * tail_k_slot_bytes as u64;
                self.rt
                    .memcpy_htod_async(
                        (tail_k_base + t_off) as *mut std::os::raw::c_void,
                        zero_buf.as_ptr().cast::<std::os::raw::c_void>(),
                        tail_k_slot_bytes,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("reset_decode_slot tail_k: {e}")))?;
            }
            self.rt.stream_synchronize(sh)?;
        }
        if slot < 4 {
            self.gdn_src_slots[slot] = -1;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — materialize a pending zero-copy GDN snapshot for
    /// physical `slot` (`gdn_src_slots[slot] >= 0`) back into live
    /// `gdn_state_all[*][slot]`, synchronize the stream, and reset
    /// `gdn_src_slots[slot] = -1`. No-op if `slot` has no pending snapshot.
    pub fn flush_gdn_snap_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let carved = self
            .exact_scratch
            .as_ref()
            .ok_or(RuntimeError::NoScratch)?
            .n_seqs
            .max(1);
        if slot >= carved {
            return Err(RuntimeError::Backend(format!(
                "flush_gdn_snap_slot: slot {slot} outside carved range 0..{}",
                carved - 1
            )));
        }
        if slot >= 4 || self.gdn_src_slots[slot] < 0 {
            return Ok(());
        }
        let src_slot = self.gdn_src_slots[slot] as u32;
        if src_slot as usize >= DF_BLOCK - 1 {
            return Err(RuntimeError::Backend(format!(
                "flush_gdn_snap_slot: invalid gdn_src_slots[{slot}] = {src_slot}"
            )));
        }
        let s = self.spec.ok_or_else(|| {
            RuntimeError::Backend("flush_gdn_snap_slot requires enable_dflash2_spec".to_owned())
        })?;
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let state_el = (self.gdn_n_v_heads as u64) * 128 * 128;
        let seq_region_el = ((DF_BLOCK as u64) - 1) * n_gdn * state_el;
        let carved_ns = carved as u64;
        let gdn_all = self.arena.slice_device_ptr(&exact.gdn_state_all);
        let sh = self.stream.handle();

        if let Some(sr) = self.spec_restore.as_mut() {
            if sr.inflight {
                self.rt.stream_synchronize(sh)?;
                sr.inflight = false;
            }
        }
        let sr = self.spec_restore.as_mut().ok_or_else(|| {
            RuntimeError::Backend("flush_gdn_snap_slot requires spec_restore".to_owned())
        })?;
        let mut ctrl_n = [0u32; 4];
        ctrl_n[slot] = src_slot + 1;
        let b = sr.staging.as_mut_bytes();
        b[..16].fill(0);
        for (i, &v) in ctrl_n.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let ctrl_dev = sr.ctrl;
        self.rt.memcpy_htod_async(
            ctrl_dev as *mut std::ffi::c_void,
            sr.staging.as_ptr().cast::<std::ffi::c_void>(),
            16,
            sh,
        )?;

        let state_kernel = if crate::forward_plan::w90_gdn_fp16snap_default() {
            "ferrite_w90_gdn_spec_restore_state_fp16snap"
        } else {
            "ferrite_w58_spec_restore_state"
        };
        let f_state = self
            .kernels
            .kernel(state_kernel)
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let mut a = KernelArgs::new();
        a.push(s.gdn_state_snaps)
            .push(gdn_all)
            .push(ctrl_dev)
            .push(state_el)
            .push(seq_region_el)
            .push(carved_ns)
            .push(n_gdn as u32)
            .push(DF_BLOCK as u32);
        launch_kernel(
            f_state,
            [n_gdn as u32, 4, carved_ns as u32],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )?;
        self.rt.stream_synchronize(sh)?;
        if let Some(sr) = self.spec_restore.as_mut() {
            sr.inflight = false;
        }
        self.gdn_src_slots[slot] = -1;
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — device-to-device copy of ONE physical QSA KV page
    /// (`k_pages`, `v_pages`, `k_scales`, `v_scales`, and `blk_k`) across all
    /// QSA layers for Copy-on-Write partial-page fork detaches.
    pub fn copy_qsa_kv_page(
        &mut self,
        src_phys_page: u32,
        dst_phys_page: u32,
    ) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let pages = exact.qsa_pages.max(1) as u64;
        if (src_phys_page as u64) >= pages || (dst_phys_page as u64) >= pages {
            return Err(RuntimeError::Backend(format!(
                "copy_qsa_kv_page: src={src_phys_page} dst={dst_phys_page} outside 0..{pages}"
            )));
        }
        if src_phys_page == dst_phys_page {
            return Ok(());
        }
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count();
        let ns_qsa = if exact.shared_qsa_pool {
            1u64
        } else {
            exact.n_seqs.max(1) as u64
        };
        let heads = self.cfg_snapshot.n_kv_heads as u64;
        let hd = self.cfg_snapshot.head_dim as u64;
        let page_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
        let scale_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let bkey_stride = 128u64 * 2;
        let sh = self.stream.handle();
        let kp_base = self.arena.slice_device_ptr(&exact.qsa_k_pages_all);
        let vp_base = self.arena.slice_device_ptr(&exact.qsa_v_pages_all);
        let ks_base = self.arena.slice_device_ptr(&exact.qsa_k_scales_all);
        let vs_base = self.arena.slice_device_ptr(&exact.qsa_v_scales_all);
        let bk_base = self.arena.slice_device_ptr(&exact.qsa_idx_blk_k_all);
        let src_pg = src_phys_page as u64;
        let dst_pg = dst_phys_page as u64;
        for qi in 0..n_qsa {
            let pool_idx = (qi as u64) * ns_qsa;
            let base_pg = pool_idx * pages;
            let p_src = (base_pg + src_pg) * page_stride;
            let p_dst = (base_pg + dst_pg) * page_stride;
            let s_src = (base_pg + src_pg) * scale_stride;
            let s_dst = (base_pg + dst_pg) * scale_stride;
            let b_src = (base_pg + src_pg) * bkey_stride;
            let b_dst = (base_pg + dst_pg) * bkey_stride;
            self.rt.memcpy_dtod_async(
                (kp_base + p_dst) as *mut std::ffi::c_void,
                (kp_base + p_src) as *const std::ffi::c_void,
                page_stride as usize,
                sh,
            )?;
            self.rt.memcpy_dtod_async(
                (vp_base + p_dst) as *mut std::ffi::c_void,
                (vp_base + p_src) as *const std::ffi::c_void,
                page_stride as usize,
                sh,
            )?;
            self.rt.memcpy_dtod_async(
                (ks_base + s_dst) as *mut std::ffi::c_void,
                (ks_base + s_src) as *const std::ffi::c_void,
                scale_stride as usize,
                sh,
            )?;
            self.rt.memcpy_dtod_async(
                (vs_base + s_dst) as *mut std::ffi::c_void,
                (vs_base + s_src) as *const std::ffi::c_void,
                scale_stride as usize,
                sh,
            )?;
            self.rt.memcpy_dtod_async(
                (bk_base + b_dst) as *mut std::ffi::c_void,
                (bk_base + b_src) as *const std::ffi::c_void,
                bkey_stride as usize,
                sh,
            )?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Wave 78B: host-RAM recurrent state checkpoints (prefix caching)
    // ------------------------------------------------------------------

    /// D2H-copy the three persistent recurrent planes (`gdn_state_all`,
    /// `gdn_conv_state_all`, `ple_conv_hist_bf16`) into host RAM. Together
    /// with the QSA KV pages still resident in VRAM for the same token
    /// prefix, this snapshot lets a later request resume at this position
    /// without re-prefilling the shared prefix (~60 MiB at the live
    /// geometry). Syncs the stream before returning.
    pub fn save_recurrent_checkpoint(&mut self) -> Result<RecurrentCheckpoint, RuntimeError> {
        let (p0, p1, p2, p3, b0, b1, b2, b3) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.gdn_state_all),
                self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
                self.arena.slice_device_ptr(&exact.qsa_idx_tail_k_all),
                exact.gdn_state_all.byte_len,
                exact.gdn_conv_state_all.byte_len,
                exact.ple_conv_hist_bf16.byte_len,
                exact.qsa_idx_tail_k_all.byte_len,
            )
        };
        let total = b0 + b1 + b2 + b3;
        let sh = self.stream.handle();
        // Wave 83: reuse a single pinned D2H staging buffer to avoid ROCm's
        // internal pageable bounce copy + zero-faulting 61.6 MiB before DMA.
        if self.host_ckpt_staging.is_none() && total > 0 {
            self.host_ckpt_staging = PinnedHost::alloc(&self.rt, total).ok();
        }
        if let Some(pin) = self.host_ckpt_staging.as_mut() {
            let base_host = pin.as_mut_ptr().cast::<u8>();
            let off0 = 0usize;
            let off1 = b0;
            let off2 = b0 + b1;
            let off3 = b0 + b1 + b2;
            for (dev, off, len) in [(p0, off0, b0), (p1, off1, b1), (p2, off2, b2), (p3, off3, b3)] {
                self.rt
                    .memcpy_dtoh_async(
                        unsafe { base_host.add(off) } as *mut std::os::raw::c_void,
                        dev as *const std::os::raw::c_void,
                        len,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("checkpoint d2h: {e}")))?;
            }
            self.rt.stream_synchronize(sh)?;
            let slice = unsafe { std::slice::from_raw_parts(base_host, total) };
            return Ok(RecurrentCheckpoint {
                gdn_state: slice[off0..off1].to_vec(),
                gdn_conv_state: slice[off1..off2].to_vec(),
                ple_conv_hist: slice[off2..off3].to_vec(),
                qsa_idx_tail_k: slice[off3..total].to_vec(),
            });
        }
        let mut ckpt = RecurrentCheckpoint {
            gdn_state: vec![0u8; b0],
            gdn_conv_state: vec![0u8; b1],
            ple_conv_hist: vec![0u8; b2],
            qsa_idx_tail_k: vec![0u8; b3],
        };
        for (dev, dst) in [
            (p0, &mut ckpt.gdn_state),
            (p1, &mut ckpt.gdn_conv_state),
            (p2, &mut ckpt.ple_conv_hist),
            (p3, &mut ckpt.qsa_idx_tail_k),
        ] {
            self.rt
                .memcpy_dtoh_async(
                    dst.as_mut_ptr() as *mut std::os::raw::c_void,
                    dev as *const std::os::raw::c_void,
                    dst.len(),
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("checkpoint d2h: {e}")))?;
        }
        self.rt.stream_synchronize(sh)?;
        Ok(ckpt)
    }

    /// H2D-copy a [`save_recurrent_checkpoint`] snapshot back into the
    /// three recurrent planes and reset the transient per-seq slots exactly
    /// like [`reset_all_decode_state`](Self::reset_all_decode_state) (minus
    /// the zeroing, which the snapshot replaces). The caller resumes the
    /// trunk at the position the snapshot was taken at.
    pub fn restore_recurrent_checkpoint(
        &mut self,
        ckpt: &RecurrentCheckpoint,
    ) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let (p0, p1, p2, p3, b0, b1, b2, b3) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            for (slice_len, src_len) in [
                (exact.gdn_state_all.byte_len, ckpt.gdn_state.len()),
                (exact.gdn_conv_state_all.byte_len, ckpt.gdn_conv_state.len()),
                (exact.ple_conv_hist_bf16.byte_len, ckpt.ple_conv_hist.len()),
                (exact.qsa_idx_tail_k_all.byte_len, ckpt.qsa_idx_tail_k.len()),
            ] {
                if src_len != slice_len {
                    return Err(RuntimeError::Backend(format!(
                        "checkpoint plane size {src_len} != carve {slice_len}"
                    )));
                }
            }
            (
                self.arena.slice_device_ptr(&exact.gdn_state_all),
                self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
                self.arena.slice_device_ptr(&exact.qsa_idx_tail_k_all),
                exact.gdn_state_all.byte_len,
                exact.gdn_conv_state_all.byte_len,
                exact.ple_conv_hist_bf16.byte_len,
                exact.qsa_idx_tail_k_all.byte_len,
            )
        };
        let total = b0 + b1 + b2 + b3;
        let sh = self.stream.handle();
        if self.host_ckpt_staging.is_none() && total > 0 {
            self.host_ckpt_staging = PinnedHost::alloc(&self.rt, total).ok();
        }
        let srcs: [(u64, &[u8]); 4] = [
            (p0, &ckpt.gdn_state),
            (p1, &ckpt.gdn_conv_state),
            (p2, &ckpt.ple_conv_hist),
            (p3, &ckpt.qsa_idx_tail_k),
        ];
        if let Some(pin) = self.host_ckpt_staging.as_mut() {
            let base_host = pin.as_mut_ptr().cast::<u8>();
            let mut off = 0usize;
            for (dev, src) in srcs {
                let len = src.len();
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(base_host.add(off), len) };
                dst_slice.copy_from_slice(src);
                self.rt
                    .memcpy_htod_async(
                        dev as *mut std::os::raw::c_void,
                        unsafe { base_host.add(off) } as *const std::os::raw::c_void,
                        len,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("checkpoint h2d: {e}")))?;
                off += len;
            }
        } else {
            for (dev, src) in srcs {
                self.rt
                    .memcpy_htod_async(
                        dev as *mut std::os::raw::c_void,
                        src.as_ptr() as *const std::os::raw::c_void,
                        src.len(),
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("checkpoint h2d: {e}")))?;
            }
        }
        self.rt.stream_synchronize(sh)?;
        self.seq_slot = 0;
        self.batch_seqs = 1;
        self.active_slots = [0, 1, 2, 3];
        self.gdn_src_slots = [-1; 4];
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 97 / v0.2 — D2H-copy ONLY physical `slot`'s single-sequence slice
    /// from `gdn_state_all`, `gdn_conv_state_all`, `ple_conv_hist_bf16`, and
    /// `qsa_idx_tail_k_all` into a slot-independent single-seq
    /// [`RecurrentCheckpoint`] (~61.6 MiB). Automatically calls
    /// [`flush_gdn_snap_slot`](Self::flush_gdn_snap_slot) first so zero-copy
    /// FP16 GDN snapshots are materialized before D2H.
    pub fn save_recurrent_checkpoint_slot(
        &mut self,
        slot: usize,
    ) -> Result<RecurrentCheckpoint, RuntimeError> {
        self.flush_gdn_snap_slot(slot)?;
        let (carved_ns, p0, p1, p2, p3) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            let carved = exact.n_seqs.max(1);
            if slot >= carved {
                return Err(RuntimeError::Backend(format!(
                    "save_recurrent_checkpoint_slot: slot {slot} outside 0..{}",
                    carved - 1
                )));
            }
            (
                carved as u64,
                self.arena.slice_device_ptr(&exact.gdn_state_all),
                self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
                self.arena.slice_device_ptr(&exact.qsa_idx_tail_k_all),
            )
        };
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count();
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count();
        let gdn_state_slot = (self.gdn_n_v_heads as usize) * 128 * 128 * 4;
        let gdn_conv_slot = 3 * (off.conv_ch as usize) * 2;
        let ple_hist_slot = ple_exact::PLE_HIST * PLE_HN * 2;
        let tail_k_slot = 16 * 128 * 2;
        let b0 = n_gdn * gdn_state_slot;
        let b1 = n_gdn * gdn_conv_slot;
        let b2 = ple_hist_slot;
        let b3 = n_qsa * tail_k_slot;
        let total = b0 + b1 + b2 + b3;
        let slot_u64 = slot as u64;
        let sh = self.stream.handle();

        if self
            .host_ckpt_staging
            .as_ref()
            .is_none_or(|p| p.bytes() < total)
            && total > 0
        {
            self.host_ckpt_staging = PinnedHost::alloc(&self.rt, total).ok();
        }
        if let Some(pin) = self.host_ckpt_staging.as_mut() {
            if pin.bytes() >= total {
                let base_host = pin.as_mut_ptr().cast::<u8>();
                let off0 = 0usize;
                let off1 = b0;
                let off2 = b0 + b1;
                let off3 = b0 + b1 + b2;
                for gi in 0..n_gdn {
                    let s_dev = p0 + ((gi as u64) * carved_ns + slot_u64) * gdn_state_slot as u64;
                    self.rt
                        .memcpy_dtoh_async(
                            unsafe { base_host.add(off0 + gi * gdn_state_slot) }
                                as *mut std::os::raw::c_void,
                            s_dev as *const std::os::raw::c_void,
                            gdn_state_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
                    let c_dev = p1 + ((gi as u64) * carved_ns + slot_u64) * gdn_conv_slot as u64;
                    self.rt
                        .memcpy_dtoh_async(
                            unsafe { base_host.add(off1 + gi * gdn_conv_slot) }
                                as *mut std::os::raw::c_void,
                            c_dev as *const std::os::raw::c_void,
                            gdn_conv_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
                }
                let ple_dev = p2 + slot_u64 * ple_hist_slot as u64;
                self.rt
                    .memcpy_dtoh_async(
                        unsafe { base_host.add(off2) } as *mut std::os::raw::c_void,
                        ple_dev as *const std::os::raw::c_void,
                        ple_hist_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
                for qi in 0..n_qsa {
                    let t_dev = p3 + ((qi as u64) * carved_ns + slot_u64) * tail_k_slot as u64;
                    self.rt
                        .memcpy_dtoh_async(
                            unsafe { base_host.add(off3 + qi * tail_k_slot) }
                                as *mut std::os::raw::c_void,
                            t_dev as *const std::os::raw::c_void,
                            tail_k_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
                }
                self.rt.stream_synchronize(sh)?;
                let slice = unsafe { std::slice::from_raw_parts(base_host, total) };
                return Ok(RecurrentCheckpoint {
                    gdn_state: slice[off0..off1].to_vec(),
                    gdn_conv_state: slice[off1..off2].to_vec(),
                    ple_conv_hist: slice[off2..off3].to_vec(),
                    qsa_idx_tail_k: slice[off3..total].to_vec(),
                });
            }
        }
        let mut ckpt = RecurrentCheckpoint {
            gdn_state: vec![0u8; b0],
            gdn_conv_state: vec![0u8; b1],
            ple_conv_hist: vec![0u8; b2],
            qsa_idx_tail_k: vec![0u8; b3],
        };
        for gi in 0..n_gdn {
            let s_dev = p0 + ((gi as u64) * carved_ns + slot_u64) * gdn_state_slot as u64;
            self.rt
                .memcpy_dtoh_async(
                    ckpt.gdn_state[gi * gdn_state_slot..].as_mut_ptr()
                        as *mut std::os::raw::c_void,
                    s_dev as *const std::os::raw::c_void,
                    gdn_state_slot,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
            let c_dev = p1 + ((gi as u64) * carved_ns + slot_u64) * gdn_conv_slot as u64;
            self.rt
                .memcpy_dtoh_async(
                    ckpt.gdn_conv_state[gi * gdn_conv_slot..].as_mut_ptr()
                        as *mut std::os::raw::c_void,
                    c_dev as *const std::os::raw::c_void,
                    gdn_conv_slot,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
        }
        let ple_dev = p2 + slot_u64 * ple_hist_slot as u64;
        self.rt
            .memcpy_dtoh_async(
                ckpt.ple_conv_hist.as_mut_ptr() as *mut std::os::raw::c_void,
                ple_dev as *const std::os::raw::c_void,
                ple_hist_slot,
                sh,
            )
            .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
        for qi in 0..n_qsa {
            let t_dev = p3 + ((qi as u64) * carved_ns + slot_u64) * tail_k_slot as u64;
            self.rt
                .memcpy_dtoh_async(
                    ckpt.qsa_idx_tail_k[qi * tail_k_slot..].as_mut_ptr()
                        as *mut std::os::raw::c_void,
                    t_dev as *const std::os::raw::c_void,
                    tail_k_slot,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("slot checkpoint d2h: {e}")))?;
        }
        self.rt.stream_synchronize(sh)?;
        Ok(ckpt)
    }

    /// Wave 97 / v0.2 — H2D-restore a single-sequence [`RecurrentCheckpoint`]
    /// into ONLY physical `slot` across all layers, resetting only
    /// `gdn_src_slots[slot] = -1` and leaving all sibling slots untouched.
    pub fn restore_recurrent_checkpoint_slot(
        &mut self,
        slot: usize,
        ckpt: &RecurrentCheckpoint,
    ) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        let (carved_ns, p0, p1, p2, p3) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            let carved = exact.n_seqs.max(1);
            if slot >= carved {
                return Err(RuntimeError::Backend(format!(
                    "restore_recurrent_checkpoint_slot: slot {slot} outside 0..{}",
                    carved - 1
                )));
            }
            (
                carved as u64,
                self.arena.slice_device_ptr(&exact.gdn_state_all),
                self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
                self.arena.slice_device_ptr(&exact.qsa_idx_tail_k_all),
            )
        };
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count();
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count();
        let gdn_state_slot = (self.gdn_n_v_heads as usize) * 128 * 128 * 4;
        let gdn_conv_slot = 3 * (off.conv_ch as usize) * 2;
        let ple_hist_slot = ple_exact::PLE_HIST * PLE_HN * 2;
        let tail_k_slot = 16 * 128 * 2;
        let b0 = n_gdn * gdn_state_slot;
        let b1 = n_gdn * gdn_conv_slot;
        let b2 = ple_hist_slot;
        let b3 = n_qsa * tail_k_slot;
        for (name, got, expected) in [
            ("gdn_state", ckpt.gdn_state.len(), b0),
            ("gdn_conv_state", ckpt.gdn_conv_state.len(), b1),
            ("ple_conv_hist", ckpt.ple_conv_hist.len(), b2),
            ("qsa_idx_tail_k", ckpt.qsa_idx_tail_k.len(), b3),
        ] {
            if got != expected {
                return Err(RuntimeError::Backend(format!(
                    "restore_recurrent_checkpoint_slot: {name} size {got} != single-seq {expected}"
                )));
            }
        }
        let total = b0 + b1 + b2 + b3;
        let slot_u64 = slot as u64;
        let sh = self.stream.handle();
        if self
            .host_ckpt_staging
            .as_ref()
            .is_none_or(|p| p.bytes() < total)
            && total > 0
        {
            self.host_ckpt_staging = PinnedHost::alloc(&self.rt, total).ok();
        }
        if let Some(pin) = self.host_ckpt_staging.as_mut() {
            if pin.bytes() >= total {
                let base_host = pin.as_mut_ptr().cast::<u8>();
                let off0 = 0usize;
                let off1 = b0;
                let off2 = b0 + b1;
                let off3 = b0 + b1 + b2;
                unsafe {
                    std::slice::from_raw_parts_mut(base_host.add(off0), b0)
                        .copy_from_slice(&ckpt.gdn_state);
                    std::slice::from_raw_parts_mut(base_host.add(off1), b1)
                        .copy_from_slice(&ckpt.gdn_conv_state);
                    std::slice::from_raw_parts_mut(base_host.add(off2), b2)
                        .copy_from_slice(&ckpt.ple_conv_hist);
                    std::slice::from_raw_parts_mut(base_host.add(off3), b3)
                        .copy_from_slice(&ckpt.qsa_idx_tail_k);
                }
                for gi in 0..n_gdn {
                    let s_dev = p0 + ((gi as u64) * carved_ns + slot_u64) * gdn_state_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            s_dev as *mut std::os::raw::c_void,
                            unsafe { base_host.add(off0 + gi * gdn_state_slot) }
                                as *const std::os::raw::c_void,
                            gdn_state_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                    let c_dev = p1 + ((gi as u64) * carved_ns + slot_u64) * gdn_conv_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            c_dev as *mut std::os::raw::c_void,
                            unsafe { base_host.add(off1 + gi * gdn_conv_slot) }
                                as *const std::os::raw::c_void,
                            gdn_conv_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                }
                let ple_dev = p2 + slot_u64 * ple_hist_slot as u64;
                self.rt
                    .memcpy_htod_async(
                        ple_dev as *mut std::os::raw::c_void,
                        unsafe { base_host.add(off2) } as *const std::os::raw::c_void,
                        ple_hist_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                for qi in 0..n_qsa {
                    let t_dev = p3 + ((qi as u64) * carved_ns + slot_u64) * tail_k_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            t_dev as *mut std::os::raw::c_void,
                            unsafe { base_host.add(off3 + qi * tail_k_slot) }
                                as *const std::os::raw::c_void,
                            tail_k_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                }
            } else {
                for gi in 0..n_gdn {
                    let s_dev = p0 + ((gi as u64) * carved_ns + slot_u64) * gdn_state_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            s_dev as *mut std::os::raw::c_void,
                            ckpt.gdn_state[gi * gdn_state_slot..].as_ptr()
                                as *const std::os::raw::c_void,
                            gdn_state_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                    let c_dev = p1 + ((gi as u64) * carved_ns + slot_u64) * gdn_conv_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            c_dev as *mut std::os::raw::c_void,
                            ckpt.gdn_conv_state[gi * gdn_conv_slot..].as_ptr()
                                as *const std::os::raw::c_void,
                            gdn_conv_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                }
                let ple_dev = p2 + slot_u64 * ple_hist_slot as u64;
                self.rt
                    .memcpy_htod_async(
                        ple_dev as *mut std::os::raw::c_void,
                        ckpt.ple_conv_hist.as_ptr() as *const std::os::raw::c_void,
                        ple_hist_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                for qi in 0..n_qsa {
                    let t_dev = p3 + ((qi as u64) * carved_ns + slot_u64) * tail_k_slot as u64;
                    self.rt
                        .memcpy_htod_async(
                            t_dev as *mut std::os::raw::c_void,
                            ckpt.qsa_idx_tail_k[qi * tail_k_slot..].as_ptr()
                                as *const std::os::raw::c_void,
                            tail_k_slot,
                            sh,
                        )
                        .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                }
            }
        } else {
            for gi in 0..n_gdn {
                let s_dev = p0 + ((gi as u64) * carved_ns + slot_u64) * gdn_state_slot as u64;
                self.rt
                    .memcpy_htod_async(
                        s_dev as *mut std::os::raw::c_void,
                        ckpt.gdn_state[gi * gdn_state_slot..].as_ptr()
                            as *const std::os::raw::c_void,
                        gdn_state_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
                let c_dev = p1 + ((gi as u64) * carved_ns + slot_u64) * gdn_conv_slot as u64;
                self.rt
                    .memcpy_htod_async(
                        c_dev as *mut std::os::raw::c_void,
                        ckpt.gdn_conv_state[gi * gdn_conv_slot..].as_ptr()
                            as *const std::os::raw::c_void,
                        gdn_conv_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
            }
            let ple_dev = p2 + slot_u64 * ple_hist_slot as u64;
            self.rt
                .memcpy_htod_async(
                    ple_dev as *mut std::os::raw::c_void,
                    ckpt.ple_conv_hist.as_ptr() as *const std::os::raw::c_void,
                    ple_hist_slot,
                    sh,
                )
                .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
            for qi in 0..n_qsa {
                let t_dev = p3 + ((qi as u64) * carved_ns + slot_u64) * tail_k_slot as u64;
                self.rt
                    .memcpy_htod_async(
                        t_dev as *mut std::os::raw::c_void,
                        ckpt.qsa_idx_tail_k[qi * tail_k_slot..].as_ptr()
                            as *const std::os::raw::c_void,
                        tail_k_slot,
                        sh,
                    )
                    .map_err(|e| RuntimeError::Backend(format!("slot checkpoint h2d: {e}")))?;
            }
        }
        self.rt.stream_synchronize(sh)?;
        if slot < 4 {
            self.gdn_src_slots[slot] = -1;
        }
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        Ok(())
    }

    /// Wave 80: D2H-backup the leading `n_pages` of QSA KV + block-key pages
    /// across all QSA layers (for sequence 0). Used so a short auxiliary request
    /// (e.g. 267-token background call) can borrow pages `0..n_pages` and then
    /// restore them in <1 ms without evicting a 35K–640K session from VRAM.
    pub fn save_qsa_kv_prefix_pages(&self, n_pages: usize) -> Result<QsaKvPrefixBackup, RuntimeError> {
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let n_pages = n_pages.min(exact.qsa_pages);
        let n_qsa = (0..self.cfg_snapshot.n_layers).filter(|l| l % 4 == 3).count();
        let ns_qsa = if exact.shared_qsa_pool {
            1u64
        } else {
            exact.n_seqs.max(1) as u64
        };
        let pages = exact.qsa_pages.max(1) as u64;
        let heads = self.cfg_snapshot.n_kv_heads as u64;
        let hd = self.cfg_snapshot.head_dim as u64;
        let page_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
        let scale_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let bkey_stride = 128u64 * 2;
        let copy_page_bytes = (n_pages as u64 * page_stride) as usize;
        let copy_scale_bytes = (n_pages as u64 * scale_stride) as usize;
        let copy_bkey_bytes = (n_pages as u64 * bkey_stride) as usize;

        let mut backup = QsaKvPrefixBackup {
            n_pages,
            k_pages: (0..n_qsa).map(|_| vec![0u8; copy_page_bytes]).collect(),
            v_pages: (0..n_qsa).map(|_| vec![0u8; copy_page_bytes]).collect(),
            k_scales: (0..n_qsa).map(|_| vec![0u8; copy_scale_bytes]).collect(),
            v_scales: (0..n_qsa).map(|_| vec![0u8; copy_scale_bytes]).collect(),
            blk_k: (0..n_qsa).map(|_| vec![0u8; copy_bkey_bytes]).collect(),
        };
        if n_pages == 0 {
            return Ok(backup);
        }
        let sh = self.stream.handle();
        let kp_base = self.arena.slice_device_ptr(&exact.qsa_k_pages_all);
        let vp_base = self.arena.slice_device_ptr(&exact.qsa_v_pages_all);
        let ks_base = self.arena.slice_device_ptr(&exact.qsa_k_scales_all);
        let vs_base = self.arena.slice_device_ptr(&exact.qsa_v_scales_all);
        let bk_base = self.arena.slice_device_ptr(&exact.qsa_idx_blk_k_all);
        for qi in 0..n_qsa {
            let slot_idx = (qi as u64) * ns_qsa;
            let p_off = slot_idx * pages * page_stride;
            let s_off = slot_idx * pages * scale_stride;
            let b_off = slot_idx * pages * bkey_stride;
            self.rt.memcpy_dtoh_async(backup.k_pages[qi].as_mut_ptr() as *mut _, (kp_base + p_off) as *const _, copy_page_bytes, sh)?;
            self.rt.memcpy_dtoh_async(backup.v_pages[qi].as_mut_ptr() as *mut _, (vp_base + p_off) as *const _, copy_page_bytes, sh)?;
            self.rt.memcpy_dtoh_async(backup.k_scales[qi].as_mut_ptr() as *mut _, (ks_base + s_off) as *const _, copy_scale_bytes, sh)?;
            self.rt.memcpy_dtoh_async(backup.v_scales[qi].as_mut_ptr() as *mut _, (vs_base + s_off) as *const _, copy_scale_bytes, sh)?;
            self.rt.memcpy_dtoh_async(backup.blk_k[qi].as_mut_ptr() as *mut _, (bk_base + b_off) as *const _, copy_bkey_bytes, sh)?;
        }
        self.rt.stream_synchronize(sh)?;
        Ok(backup)
    }

    /// Wave 80: H2D-restore a [`QsaKvPrefixBackup`] after a short auxiliary
    /// request finishes, keeping the main long session's VRAM KV intact.
    pub fn restore_qsa_kv_prefix_pages(&mut self, backup: &QsaKvPrefixBackup) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        if backup.n_pages == 0 {
            return Ok(());
        }
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        if backup.n_pages > exact.qsa_pages {
            return Err(RuntimeError::Backend(format!(
                "restore_qsa_kv_prefix_pages: backup n_pages {} > carved {}",
                backup.n_pages, exact.qsa_pages
            )));
        }
        let n_qsa = backup.k_pages.len();
        let ns_qsa = if exact.shared_qsa_pool {
            1u64
        } else {
            exact.n_seqs.max(1) as u64
        };
        let pages = exact.qsa_pages.max(1) as u64;
        let heads = self.cfg_snapshot.n_kv_heads as u64;
        let hd = self.cfg_snapshot.head_dim as u64;
        let page_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
        let scale_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let bkey_stride = 128u64 * 2;
        let sh = self.stream.handle();
        let kp_base = self.arena.slice_device_ptr(&exact.qsa_k_pages_all);
        let vp_base = self.arena.slice_device_ptr(&exact.qsa_v_pages_all);
        let ks_base = self.arena.slice_device_ptr(&exact.qsa_k_scales_all);
        let vs_base = self.arena.slice_device_ptr(&exact.qsa_v_scales_all);
        let bk_base = self.arena.slice_device_ptr(&exact.qsa_idx_blk_k_all);
        for qi in 0..n_qsa {
            let slot_idx = (qi as u64) * ns_qsa;
            let p_off = slot_idx * pages * page_stride;
            let s_off = slot_idx * pages * scale_stride;
            let b_off = slot_idx * pages * bkey_stride;
            self.rt.memcpy_htod_async((kp_base + p_off) as *mut _, backup.k_pages[qi].as_ptr() as *const _, backup.k_pages[qi].len(), sh)?;
            self.rt.memcpy_htod_async((vp_base + p_off) as *mut _, backup.v_pages[qi].as_ptr() as *const _, backup.v_pages[qi].len(), sh)?;
            self.rt.memcpy_htod_async((ks_base + s_off) as *mut _, backup.k_scales[qi].as_ptr() as *const _, backup.k_scales[qi].len(), sh)?;
            self.rt.memcpy_htod_async((vs_base + s_off) as *mut _, backup.v_scales[qi].as_ptr() as *const _, backup.v_scales[qi].len(), sh)?;
            self.rt.memcpy_htod_async((bk_base + b_off) as *mut _, backup.blk_k[qi].as_ptr() as *const _, backup.blk_k[qi].len(), sh)?;
        }
        self.rt.stream_synchronize(sh)?;
        Ok(())
    }

    /// Wave 97 / v0.2 — D2H-backup an arbitrary list of physical QSA KV pages
    /// (`k_pages`, `v_pages`, `k_scales`, `v_scales`, `blk_k`) across all QSA
    /// layers in `paged_qsa_mode` (`ns_qsa = 1`). Consecutive ascending
    /// physical pages are coalesced into minimal D2H transfers while preserving
    /// logical page order inside the returned [`QsaKvPrefixBackup`].
    pub fn save_qsa_kv_pages(&self, phys_pages: &[u32]) -> Result<QsaKvPrefixBackup, RuntimeError> {
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let pages = exact.qsa_pages.max(1) as u64;
        for &pg in phys_pages {
            if (pg as u64) >= pages {
                return Err(RuntimeError::Backend(format!(
                    "save_qsa_kv_pages: phys page {pg} >= pool_pages {pages}"
                )));
            }
        }
        let n_pages = phys_pages.len();
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count();
        let ns_qsa = if exact.shared_qsa_pool {
            1u64
        } else {
            exact.n_seqs.max(1) as u64
        };
        let heads = self.cfg_snapshot.n_kv_heads as u64;
        let hd = self.cfg_snapshot.head_dim as u64;
        let page_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
        let scale_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let bkey_stride = 128u64 * 2;
        let copy_page_bytes = (n_pages as u64 * page_stride) as usize;
        let copy_scale_bytes = (n_pages as u64 * scale_stride) as usize;
        let copy_bkey_bytes = (n_pages as u64 * bkey_stride) as usize;

        if n_pages == 0 {
            return Ok(QsaKvPrefixBackup {
                n_pages: 0,
                k_pages: (0..n_qsa).map(|_| Vec::new()).collect(),
                v_pages: (0..n_qsa).map(|_| Vec::new()).collect(),
                k_scales: (0..n_qsa).map(|_| Vec::new()).collect(),
                v_scales: (0..n_qsa).map(|_| Vec::new()).collect(),
                blk_k: (0..n_qsa).map(|_| Vec::new()).collect(),
            });
        }
        let runs = coalesce_physical_page_runs(phys_pages);
        // Verify `runs` covers every logical page offset `0..n_pages` contiguously
        // before allocating uninitialized destination buffers for D2H overwrites.
        let mut covered = 0usize;
        for &(_, run_len, backup_off) in &runs {
            if backup_off != covered {
                return Err(RuntimeError::Backend(format!(
                    "save_qsa_kv_pages: non-contiguous run offset {backup_off} != {covered}"
                )));
            }
            covered += run_len;
        }
        if covered != n_pages {
            return Err(RuntimeError::Backend(format!(
                "save_qsa_kv_pages: covered {covered} pages != expected {n_pages}"
            )));
        }
        // SAFETY: `u8` has no invalid bit patterns; every byte of each returned
        // vector is overwritten by the verified contiguous D2H copies below and
        // synchronized before `backup` is returned to the caller.
        let alloc_uninit_bytes = |len: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(len);
            #[allow(clippy::uninit_vec)]
            unsafe {
                v.set_len(len);
            }
            v
        };
        let mut backup = QsaKvPrefixBackup {
            n_pages,
            k_pages: (0..n_qsa).map(|_| alloc_uninit_bytes(copy_page_bytes)).collect(),
            v_pages: (0..n_qsa).map(|_| alloc_uninit_bytes(copy_page_bytes)).collect(),
            k_scales: (0..n_qsa).map(|_| alloc_uninit_bytes(copy_scale_bytes)).collect(),
            v_scales: (0..n_qsa).map(|_| alloc_uninit_bytes(copy_scale_bytes)).collect(),
            blk_k: (0..n_qsa).map(|_| alloc_uninit_bytes(copy_bkey_bytes)).collect(),
        };
        let sh = self.stream.handle();
        let kp_base = self.arena.slice_device_ptr(&exact.qsa_k_pages_all);
        let vp_base = self.arena.slice_device_ptr(&exact.qsa_v_pages_all);
        let ks_base = self.arena.slice_device_ptr(&exact.qsa_k_scales_all);
        let vs_base = self.arena.slice_device_ptr(&exact.qsa_v_scales_all);
        let bk_base = self.arena.slice_device_ptr(&exact.qsa_idx_blk_k_all);
        for qi in 0..n_qsa {
            let layer_base_pg = (qi as u64) * ns_qsa * pages;
            for &(start_phys, run_len, backup_off) in &runs {
                let pg = layer_base_pg + start_phys as u64;
                let p_bytes = run_len * page_stride as usize;
                let s_bytes = run_len * scale_stride as usize;
                let b_bytes = run_len * bkey_stride as usize;
                let p_host = backup_off * page_stride as usize;
                let s_host = backup_off * scale_stride as usize;
                let b_host = backup_off * bkey_stride as usize;
                self.rt.memcpy_dtoh_async(
                    backup.k_pages[qi][p_host..].as_mut_ptr() as *mut _,
                    (kp_base + pg * page_stride) as *const _,
                    p_bytes,
                    sh,
                )?;
                self.rt.memcpy_dtoh_async(
                    backup.v_pages[qi][p_host..].as_mut_ptr() as *mut _,
                    (vp_base + pg * page_stride) as *const _,
                    p_bytes,
                    sh,
                )?;
                self.rt.memcpy_dtoh_async(
                    backup.k_scales[qi][s_host..].as_mut_ptr() as *mut _,
                    (ks_base + pg * scale_stride) as *const _,
                    s_bytes,
                    sh,
                )?;
                self.rt.memcpy_dtoh_async(
                    backup.v_scales[qi][s_host..].as_mut_ptr() as *mut _,
                    (vs_base + pg * scale_stride) as *const _,
                    s_bytes,
                    sh,
                )?;
                self.rt.memcpy_dtoh_async(
                    backup.blk_k[qi][b_host..].as_mut_ptr() as *mut _,
                    (bk_base + pg * bkey_stride) as *const _,
                    b_bytes,
                    sh,
                )?;
            }
        }
        self.rt.stream_synchronize(sh)?;
        Ok(backup)
    }

    /// Wave 97 / v0.2 — H2D-restore a [`QsaKvPrefixBackup`] into the target
    /// physical page list `phys_pages` (which may differ from the physical
    /// pages saved earlier), coalescing contiguous runs into minimal H2D
    /// transfers across all QSA layers.
    pub fn restore_qsa_kv_pages(
        &mut self,
        phys_pages: &[u32],
        backup: &QsaKvPrefixBackup,
    ) -> Result<(), RuntimeError> {
        self.wait_spec_restore()?;
        if phys_pages.len() != backup.n_pages {
            return Err(RuntimeError::Backend(format!(
                "restore_qsa_kv_pages: phys_pages len {} != backup.n_pages {}",
                phys_pages.len(),
                backup.n_pages
            )));
        }
        if backup.n_pages == 0 {
            return Ok(());
        }
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let pages = exact.qsa_pages.max(1) as u64;
        for &pg in phys_pages {
            if (pg as u64) >= pages {
                return Err(RuntimeError::Backend(format!(
                    "restore_qsa_kv_pages: phys page {pg} >= pool_pages {pages}"
                )));
            }
        }
        let n_qsa = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 == 3)
            .count();
        if backup.k_pages.len() != n_qsa
            || backup.v_pages.len() != n_qsa
            || backup.k_scales.len() != n_qsa
            || backup.v_scales.len() != n_qsa
            || backup.blk_k.len() != n_qsa
        {
            return Err(RuntimeError::Backend(format!(
                "restore_qsa_kv_pages: backup layer count mismatch (expected {n_qsa})"
            )));
        }
        let ns_qsa = if exact.shared_qsa_pool {
            1u64
        } else {
            exact.n_seqs.max(1) as u64
        };
        let heads = self.cfg_snapshot.n_kv_heads as u64;
        let hd = self.cfg_snapshot.head_dim as u64;
        let page_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
        let scale_stride = heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
        let bkey_stride = 128u64 * 2;
        let exp_page_bytes = backup.n_pages * page_stride as usize;
        let exp_scale_bytes = backup.n_pages * scale_stride as usize;
        let exp_bkey_bytes = backup.n_pages * bkey_stride as usize;
        for qi in 0..n_qsa {
            if backup.k_pages[qi].len() != exp_page_bytes
                || backup.v_pages[qi].len() != exp_page_bytes
                || backup.k_scales[qi].len() != exp_scale_bytes
                || backup.v_scales[qi].len() != exp_scale_bytes
                || backup.blk_k[qi].len() != exp_bkey_bytes
            {
                return Err(RuntimeError::Backend(format!(
                    "restore_qsa_kv_pages: layer {qi} buffer byte length mismatch"
                )));
            }
        }
        let runs = coalesce_physical_page_runs(phys_pages);
        let sh = self.stream.handle();
        let kp_base = self.arena.slice_device_ptr(&exact.qsa_k_pages_all);
        let vp_base = self.arena.slice_device_ptr(&exact.qsa_v_pages_all);
        let ks_base = self.arena.slice_device_ptr(&exact.qsa_k_scales_all);
        let vs_base = self.arena.slice_device_ptr(&exact.qsa_v_scales_all);
        let bk_base = self.arena.slice_device_ptr(&exact.qsa_idx_blk_k_all);
        for qi in 0..n_qsa {
            let layer_base_pg = (qi as u64) * ns_qsa * pages;
            for &(start_phys, run_len, backup_off) in &runs {
                let pg = layer_base_pg + start_phys as u64;
                let p_bytes = run_len * page_stride as usize;
                let s_bytes = run_len * scale_stride as usize;
                let b_bytes = run_len * bkey_stride as usize;
                let p_host = backup_off * page_stride as usize;
                let s_host = backup_off * scale_stride as usize;
                let b_host = backup_off * bkey_stride as usize;
                self.rt.memcpy_htod_async(
                    (kp_base + pg * page_stride) as *mut _,
                    backup.k_pages[qi][p_host..].as_ptr() as *const _,
                    p_bytes,
                    sh,
                )?;
                self.rt.memcpy_htod_async(
                    (vp_base + pg * page_stride) as *mut _,
                    backup.v_pages[qi][p_host..].as_ptr() as *const _,
                    p_bytes,
                    sh,
                )?;
                self.rt.memcpy_htod_async(
                    (ks_base + pg * scale_stride) as *mut _,
                    backup.k_scales[qi][s_host..].as_ptr() as *const _,
                    s_bytes,
                    sh,
                )?;
                self.rt.memcpy_htod_async(
                    (vs_base + pg * scale_stride) as *mut _,
                    backup.v_scales[qi][s_host..].as_ptr() as *const _,
                    s_bytes,
                    sh,
                )?;
                self.rt.memcpy_htod_async(
                    (bk_base + pg * bkey_stride) as *mut _,
                    backup.blk_k[qi][b_host..].as_ptr() as *const _,
                    b_bytes,
                    sh,
                )?;
            }
        }
        self.rt.stream_synchronize(sh)?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Wave 32A: DFlash2 speculative decoding (tap capture + rollback)
    // ------------------------------------------------------------------

    /// `true` when the exact trunk runs the DFlash2 spec tape (tap gather
    /// + per-token GDN state snapshots + pre-step conv history snapshots).
    pub const fn dflash2_spec_enabled(&self) -> bool {
        self.spec.is_some()
    }

    /// Wave 41B probe seam: the carved DFlash2 spec snapshot planes
    /// (`None` before [`enable_dflash2_spec`](Self::enable_dflash2_spec)).
    pub const fn spec_snapshots(&self) -> Option<SpecSnapshots> {
        self.spec
    }

    /// Wave 40A debug seam: (conv, recurrent, qknorm, attn) launch counts
    /// of the last `dispatch_exact_steps` call (the multi-seq bench prints
    /// them to prove the parallel spec phases run ONE launch each).
    pub fn dflash2_spec_launch_counts(&self) -> (u32, u32, u32, u32) {
        self.spec_launch_counts
    }

    /// Allocate the rollback snapshot planes and switch the exact trunk to
    /// the spec tape. Called ONCE at setup time (before the decode loop):
    /// the `hipMalloc` is startup-time, zero steady-state allocations.
    /// Supports the chain path (`batch_seqs = 1`) AND the Wave 38B
    /// multi-seq path (up to the carved per-seq range): the snapshot
    /// planes then hold ONE contiguous c=1-sized region per sequence
    /// (`[seq][t][layer][...]`), so each sequence rolls back with its own
    /// one-contiguous-copy restore. Requires the exact trunk and a
    /// container carrying the DFlash2 drafter.
    pub fn enable_dflash2_spec(&mut self) -> Result<(), RuntimeError> {
        if self.spec.is_some() {
            return Ok(());
        }
        let exact = self.exact_scratch.as_ref().ok_or_else(|| {
            RuntimeError::Backend("dflash2 spec needs new_with_bindings_exact".to_owned())
        })?;
        let c = exact.n_seqs.max(1);
        if c > 4 {
            return Err(RuntimeError::Backend(format!(
                "dflash2 spec supports --batch-seqs 1..=4, the carve holds {c} seq slots"
            )));
        }
        if self.cfg_snapshot.dflash2_layers == 0 {
            return Err(RuntimeError::Backend(
                "container carries no DFlash2 drafter (dflash2_layers = 0)".to_owned(),
            ));
        }
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let n_v = self.gdn_n_v_heads as u64;
        // Wave 42C / Wave 90 / Wave 97 snap7 carve: FP16 GDN snapshots save
        // 50% VRAM (-840 MiB at C=4: 840 MiB vs 1.68 GiB; 210 MiB at C=1)
        // when `w90_gdn_fp16snap_default()` is active, falling back to FP32
        // (`4 B/el`) when `FERRITE_W90_GDN_FP16SNAP=0`.
        let fp16_snap = crate::forward_plan::w90_gdn_fp16snap_default();
        let snap_elem_bytes: u64 = if fp16_snap { 2 } else { 4 };
        let state_el = n_v * 128 * 128;
        let snaps_el = (c as u64) * (DF_BLOCK as u64 - 1) * n_gdn * state_el;
        let conv_el = n_gdn * 3 * off.conv_ch;
        let conv_region_el = (DF_BLOCK as u64 - 1) * conv_el;
        let ple_el = ple_exact::PLE_HIST as u64 * PLE_HN as u64;
        let snaps_bytes = (snaps_el * snap_elem_bytes) as usize;
        // Wave 75E A: TWO 64 B ctrl slots ride the tail (the alternating
        // rotation pair); slot B simply goes unused when the flag is off, so
        // mid-run `set_async_gdn_commit(true)` stays sound.
        let bytes = snaps_bytes
            + (c as u64 * (conv_region_el * 2 + ple_el * 2)) as usize
            + 128; // Wave 58A D1: the restore ctrl slot(s) ride this allocation.
        let buf = {
            // Wave 32A: the trunk constructor froze the allocation
            // counters; the snapshot planes are a documented setup-time
            // allocation, so reopen the window, allocate once, re-freeze.
            self.rt.counters.unfreeze();
            let r = VramBuffer::alloc(&self.rt, bytes)
                .map_err(|e| RuntimeError::Backend(format!("spec snapshots alloc: {e}")));
            self.rt.counters.freeze();
            r?
        };
        let base = buf.ptr() as u64;
        let gdn_state_snaps = base;
        let gdn_conv_snaps = base + snaps_bytes as u64;
        let ple_conv_pre = gdn_conv_snaps + c as u64 * conv_region_el * 2;
        // c = 1 keeps the chain layout (region stride 0 selects the
        // Wave 32A `[t][layer][ns][...]` pack form byte-identically).
        let (conv_region, ple_region) = if c == 1 {
            (0, 0)
        } else {
            (conv_region_el * 2, ple_el * 2)
        };
        self.spec = Some(SpecSnapshots {
            gdn_state_snaps,
            gdn_conv_snaps,
            ple_conv_pre,
            c_seqs: c as u64,
            conv_region,
            ple_region,
        });
        self.spec_buf = Some(buf);
        // Wave 58A D1: the ctrl slots sit at the allocation's tail; the
        // pinned staging + the graph state start empty (the eager path is
        // the first call's route; capture is deferred to call 2).
        // Wave 75E A: staging B + ctrl slot B are the alternating rotation
        // pair used when async commit overlap is on.
        let staging = PinnedHost::alloc(&self.rt, 64)
            .map_err(|e| RuntimeError::Backend(format!("spec ctrl staging: {e}")))?;
        let staging_b = PinnedHost::alloc(&self.rt, 64)
            .map_err(|e| RuntimeError::Backend(format!("spec ctrl staging b: {e}")))?;
        self.spec_restore = Some(SpecRestoreState {
            ctrl: base + bytes as u64 - 128,
            ctrl_b: base + bytes as u64 - 64,
            staging,
            staging_b: Some(staging_b),
            toggle: false,
            graphs: HashMap::new(),
            seen: HashMap::new(),
            inflight: false,
            captures: 0,
            replays: 0,
        });
        self.gdn_src_slots = [-1; 4];
        Ok(())
    }

    /// Wave 41C — switch the spec dispatch between the anchor-replay
    /// VERIFY tape (the default, `anchor = true`) and the tap-capture
    /// PREFILL tape (`anchor = false`: tap gathers kept, plain in-place
    /// GDN kernels, no snapshot planes). Call `false` before the
    /// `--dflash2` prefill chunk loop and `true` before the verify loop.
    pub fn set_spec_anchor_mode(&mut self, anchor: bool) {
        self.spec_anchor_mode = anchor;
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        // Wave 97 / v0.2: in `paged_qsa_mode`, interleaved prefill chunks on
        // one slot touch only that slot's live `gdn_state_all[slot]` and never
        // overwrite `gdn_state_snaps`, so sibling decode slots' pending
        // zero-copy FP16 snapshots MUST stay intact.
        if !anchor && !self.paged_qsa_mode {
            self.gdn_src_slots = [-1; 4];
        }
    }

    /// Wave 41C: the snapshot planes the packer sees — `None` in
    /// prefill-capture mode, so every GDN/PLE pack routes the plain
    /// in-place form even while `spec` is bound.
    const fn spec_pack(&self) -> Option<SpecSnapshots> {
        if self.spec_anchor_mode {
            self.spec
        } else {
            None
        }
    }

    /// D2D copy of `n_el` 2-byte elements via `ferrite_dflash_copy_bf16`
    /// (vectorized uint4; `n_el % 8 == 0` for every caller here).
    fn d2d_copy_bf16(&self, dst: u64, src: u64, n_el: usize) -> Result<(), RuntimeError> {
        self.d2d_copy_bf16_on_stream(dst, src, n_el, self.stream.handle())
    }

    /// D2D copy of `n_el` 2-byte elements onto an explicit HIP stream.
    fn d2d_copy_bf16_on_stream(
        &self,
        dst: u64,
        src: u64,
        n_el: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), RuntimeError> {
        let f = self
            .kernels
            .kernel("ferrite_dflash_copy_bf16")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let mut a = KernelArgs::new();
        a.push(src).push(dst).push(n_el as u32);
        launch_kernel(
            f,
            [((n_el / 8 + 255) / 256) as u32, 1, 1],
            [256, 1, 1],
            0,
            stream,
            &mut a,
        )?;
        Ok(())
    }

    /// Queue the pre-step D2D snapshot of the PLE conv history (144 KiB
    /// per sequence slot) ahead of the step dispatch. The GDN conv
    /// histories are snapshotted per-token by the spec conv kernel, so
    /// they need no pre-step copy. No-op when spec mode is off.
    fn snapshot_spec_state(&self, batch_tokens: usize) -> Result<(), RuntimeError> {
        let Some(s) = self.spec else {
            return Ok(());
        };
        // Wave 41C: prefill-capture mode never rolls back — the plain
        // inject kernels roll the live history in place, so the pre-step
        // snapshot is unnecessary.
        // Wave 97: in `paged_qsa_mode`, `ferrite_w97_ple_conv_inject_bf16_spec_batched`
        // snapshots `ple_pre[slot]` inline for active slots, so skip the
        // separate pre-step D2D copy.
        if !self.spec_anchor_mode || self.paged_qsa_mode {
            return Ok(());
        }
        // Wave 75E B: in-place T=1 commit skip — a one-row spec verify block
        // commits its only row in place (every n_commit is 0 or >= block_len,
        // so restore_spec_state_seqs launches NOTHING), and the snapshot is
        // provably never read. `FERRITE_GDN_FAST_MID=1` skips the wasted D2D.
        if self.skip_pre_step_snapshot(batch_tokens) {
            return Ok(());
        }
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        // Wave 38B: multi-seq mode snapshots EVERY per-seq history slot
        // (the live plane is `[n_seqs][9][8192]` and the pre-snap region
        // layout matches); c = 1 copies the single slot exactly as before.
        let n_el = ple_exact::PLE_HIST * PLE_HN * exact.n_seqs;
        // Wave 75E A note: the caller (`execute_exact_trunk_step_positions`)
        // already ordered the main stream after `restore_done_event` via
        // `wait_spec_restore` BEFORE this copy, so the snapshot captures the
        // post-restore state bit-exactly even with async commit overlap on.
        self.d2d_copy_bf16(
            s.ple_conv_pre,
            self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16),
            n_el,
        )?;
        Ok(())
    }

    /// Wave 75E B: true when the pre-step PLE snapshot is provably unread:
    /// `FERRITE_GDN_FAST_MID=1`, spec anchor mode, and a T=1 verify block
    /// (`batch_tokens / batch_seqs == 1` — chain mode divides by 1).
    const fn skip_pre_step_snapshot(&self, batch_tokens: usize) -> bool {
        let seqs = if self.batch_seqs == 0 {
            1
        } else {
            self.batch_seqs
        };
        self.gdn_fast_mid && self.spec.is_some() && self.spec_anchor_mode && batch_tokens > 0
            && batch_tokens / seqs <= 1
    }

    /// Wave 58A / 89: capture & instantiate one spec-restore HIP graph for
    /// `(c, block_len, buf)` without executing any kernels on the GPU.
    fn capture_spec_restore_graph(
        &mut self,
        c: usize,
        block_len: usize,
        buf: bool,
        use_aux: bool,
    ) -> Result<(), RuntimeError> {
        let s = self.spec.ok_or_else(|| {
            RuntimeError::Backend("restore_spec_state needs enable_dflash2_spec".to_owned())
        })?;
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let n_v = self.gdn_n_v_heads as u64;
        let state_el = n_v * 128 * 128;
        let hist_el = 3 * off.conv_ch;
        let carved_ns = exact.n_seqs.max(1) as u64;
        let ctrl = {
            let sr = self.spec_restore.as_ref().ok_or_else(|| {
                RuntimeError::Backend("capture_spec_restore_graph needs spec_restore".to_owned())
            })?;
            if buf {
                sr.ctrl_b
            } else {
                sr.ctrl
            }
        };
        let f_state = if !self.zero_copy_gdn_restore {
            let state_kernel = if crate::forward_plan::w90_gdn_fp16snap_default() {
                "ferrite_w90_gdn_spec_restore_state_fp16snap"
            } else {
                "ferrite_w58_spec_restore_state"
            };
            Some(
                self.kernels
                    .kernel(state_kernel)
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?,
            )
        } else {
            None
        };
        let f_conv = self
            .kernels
            .kernel("ferrite_w58_spec_restore_conv")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let f_ple = self
            .kernels
            .kernel("ferrite_w58_spec_restore_ple")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let gdn_all = self.arena.slice_device_ptr(&exact.gdn_state_all);
        let conv_all = self.arena.slice_device_ptr(&exact.gdn_conv_state_all);
        let ple_gvn = self.arena.slice_device_ptr(&exact.ple_gvn_bf16);
        let ple_hist = self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16);
        let mut a1 = KernelArgs::new();
        if f_state.is_some() {
            a1.push(s.gdn_state_snaps)
                .push(gdn_all)
                .push(ctrl)
                .push(state_el)
                .push(((block_len as u64) - 1) * n_gdn * state_el)
                .push(carved_ns)
                .push(n_gdn as u32)
                .push(block_len as u32);
        }
        let mut a2 = KernelArgs::new();
        a2.push(s.gdn_conv_snaps)
            .push(conv_all)
            .push(ctrl)
            .push(hist_el)
            .push(carved_ns)
            .push(s.conv_region / 2)
            .push(n_gdn as u32)
            .push(block_len as u32);
        let mut a3 = KernelArgs::new();
        a3.push(s.ple_conv_pre)
            .push(ple_gvn)
            .push(ple_hist)
            .push(ctrl)
            .push(PLE_HN as u64)
            .push(s.ple_region / 2)
            .push(block_len as u64 * PLE_HN as u64)
            .push(block_len as u32);
        let cap_stream = if use_aux {
            self.aux_stream.as_ref().unwrap()
        } else {
            &self.stream
        };
        let restore_stream_handle = cap_stream.handle();
        cap_stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
        if let Some(f_state) = f_state {
            let state_grid_y = if c == 1 { 8 } else { 4 };
            launch_kernel(
                &f_state,
                [n_gdn as u32, state_grid_y, c as u32],
                [256, 1, 1],
                0,
                restore_stream_handle,
                &mut a1,
            )?;
        }
        launch_kernel(
            &f_conv,
            [n_gdn as u32, 2, c as u32],
            [256, 1, 1],
            0,
            restore_stream_handle,
            &mut a2,
        )?;
        launch_kernel(
            &f_ple,
            [9, 1, c as u32],
            [256, 1, 1],
            0,
            restore_stream_handle,
            &mut a3,
        )?;
        let graph = cap_stream.end_capture()?;
        let exec = graph.instantiate()?;
        let key = (c as u64, block_len as u64, buf as u64);
        let sr = self.spec_restore.as_mut().unwrap();
        sr.graphs.insert(key, exec);
        sr.captures += 1;
        Ok(())
    }

    /// Restore the persistent trunk state to the EXACT post-token-
    /// `(n_commit - 1)` state after a speculative verify step of
    /// `t_count` rows committed only `n_commit < t_count` tokens:
    ///  * GDN recurrent state: ONE contiguous D2D copy of snapshot slot
    ///    `n_commit - 1` (all 30 layers, ~0.1 ms at 60 MiB);
    ///  * GDN conv + PLE conv histories: ONE gather launch from the
    ///    pre-step snapshots + this step's own `qkv_bf16` / `ple_gvn_bf16`
    ///    rows (bit-exact by construction, no replay);
    ///  * QSA KV pages are self-healing (the next step overwrites the
    ///    rejected slots and attends only up to the committed position).
    /// No-op when everything committed (`n_commit >= t_count`). Chain
    /// mode (`n_seqs == 1`); Wave 38B multi-seq uses
    /// [`restore_spec_state_seqs`](Self::restore_spec_state_seqs).
    pub fn restore_spec_state(&mut self, n_commit: usize, t_count: usize) -> Result<(), RuntimeError> {
        self.restore_spec_state_seqs(&[n_commit], t_count)
    }

    /// Wave 38B — per-sequence speculative rollback: sequence `s` restores
    /// its OWN `(gdn_state, gdn_conv_state, ple_conv_hist)` slot to its
    /// post-token-`(n_commits[s] - 1)` state, independently of the other
    /// sequences' acceptance counts. `n_commits[s] == 0` skips that
    /// sequence entirely (nothing committed; the anchor is correct).
    ///
    /// Wave 42C snap7 gather: the spec verify's one-pass kernel already
    /// wrote the FINAL state (S_block_len) straight into `gdn_state_all`
    /// and stored the post-token snapshots; this restore copies ONLY
    /// slot `n_commits[s] - 1` per sequence with `1 <= n_commits[s] <
    /// block_len` (the 10-VGPR `ferrite_gdn_recurrent_exact_commit` gather,
    /// grid (n_gdn, 1, C), block 256). `n_commits[s] == 0` skips that
    /// sequence (dead slot); `n_commits[s] >= block_len` needs ZERO work
    /// (the direct write IS the committed state), and when EVERY
    /// sequence commits the full block the host launches NOTHING.
    /// The conv histories keep their snapshot gather (`n >= block_len`
    /// skips them — the conv kernel rolled the committed state in place)
    /// and the PLE conv history keeps its pre-step gather. Chain mode
    /// passes ONE count.
    pub fn restore_spec_state_seqs(
        &mut self,
        n_commits: &[usize],
        block_len: usize,
    ) -> Result<(), RuntimeError> {
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        let Some(s) = self.spec else {
            return Err(RuntimeError::Backend(
                "restore_spec_state needs enable_dflash2_spec".to_owned(),
            ));
        };
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let n_v = self.gdn_n_v_heads as u64;
        let state_el = n_v * 128 * 128;
        let hist_el = 3 * off.conv_ch;
        let ple_el = (ple_exact::PLE_HIST * PLE_HN) as u64;
        let carved_ns = exact.n_seqs.max(1) as u64;
        let c = n_commits.len().min(4).max(1);
        // Wave 70A: update per-sequence zero-copy GDN source slots BEFORE the
        // full-accept early return so a full-accept step resets `gdn_src_slots`
        // back to `-1` (live `gdn_state_all`) after a prior partial accept.
        if self.zero_copy_gdn_restore {
            for (slot, &n) in self.gdn_src_slots[..c]
                .iter_mut()
                .zip(n_commits[..c].iter())
            {
                if n >= block_len {
                    *slot = -1;
                } else if n > 0 {
                    *slot = (n - 1) as i32;
                }
            }
        }
        if n_commits.iter().take(c).all(|&n| n == 0 || n >= block_len) {
            return Ok(());
        }

        // Wave 69A: run restore on `aux_stream` when overlap is enabled and
        // event ops are available so `ingest_context_taps` + `draft_7_tokens`
        // can proceed concurrently on `self.stream`.
        // Wave 75E A: async commit overlap forces the SAME single aux side
        // stream even when `FERRITE_RESTORE_OVERLAP=0` — no second side stream is
        // ever created (ROCm AQL queue-starvation lesson: keep the stream count
        // minimal, reuse the one aux stream).
        let use_aux = (self.restore_overlap || self.async_gdn_commit)
            && self.aux_stream.is_some()
            && self.fork_event.is_some()
            && self.restore_done_event.is_some();

        // ---- Wave 58A D1: the graph path --------------------------------
        // ONE fixed graph structure (the three ctrl-slot restore twins)
        // serves every n_commit[0..C] combination: the host writes
        // n_commits into the PINNED staging, async-H2Ds it OUTSIDE the
        // graph, then ONE hipGraphLaunch. Capture is DEFERRED to the
        // second call per key (the Wave 33A contract); the first call
        // runs the eager burst below.
        // Wave 75E A: with the rotation on, the graph key carries the ctrl
        // slot too (the ctrl pointer is baked into each captured graph);
        // flag-off keeps a single slot-A stream of keys, behavior identical.
        let rotate = self.async_gdn_commit;
        let buf = rotate && self.spec_restore.as_ref().is_some_and(|sr| sr.toggle);
        let key = (c as u64, block_len as u64, buf as u64);
        if self.spec_restore_graph {
            let seen = {
                let mut need_aux_sync = false;
                let mut need_main_sync = false;
                let seen_val = match self.spec_restore.as_mut() {
                    Some(sr) => {
                        // Inflight guard: two restores back-to-back with no
                        // intervening stream sync sync before the pinned
                        // staging overwrite. Wave 75E A: with the rotation
                        // on this guard is provably unnecessary — restore i
                        // and i+1 use DIFFERENT staging/ctrl slots, and the
                        // reuse at i+2 rides the same stream as restore i's
                        // own H2D, so the overwrite can never race.
                        if sr.inflight && !rotate {
                            if self.restore_pending.load(Ordering::Acquire) {
                                need_aux_sync = true;
                            } else {
                                need_main_sync = true;
                            }
                            sr.inflight = false;
                        }
                        let e = sr.seen.entry(key).or_insert(0);
                        *e += 1;
                        *e
                    }
                    None => 1,
                };
                if need_aux_sync {
                    if let Some(aux) = self.aux_stream.as_ref() {
                        aux.synchronize()?;
                    }
                    self.restore_pending.store(false, Ordering::Release);
                } else if need_main_sync {
                    self.stream.synchronize()?;
                }
                seen_val
            };
            if seen >= 2 {
                // Order aux_stream strictly after any prior self.stream work
                // (e.g. zero_state or trunk writes) before touching state.
                if use_aux {
                    let aux_h = self.aux_stream.as_ref().unwrap().handle();
                    let fork_h = self.fork_event.as_ref().unwrap().handle();
                    self.rt.event_record(fork_h, self.stream.handle())?;
                    self.rt.stream_wait_event(aux_h, fork_h, 0)?;
                }
                let restore_stream_handle = if use_aux {
                    self.aux_stream.as_ref().unwrap().handle()
                } else {
                    self.stream.handle()
                };
                // Wave 75E A: pick the staging + ctrl pair for this call's
                // slot (flag off: always slot A, exactly as before).
                let ctrl = {
                    let sr = self.spec_restore.as_ref().unwrap();
                    if buf {
                        sr.ctrl_b
                    } else {
                        sr.ctrl
                    }
                };
                {
                    let sr = self.spec_restore.as_mut().unwrap();
                    let staging = if buf {
                        sr.staging_b.as_mut().unwrap()
                    } else {
                        &mut sr.staging
                    };
                    let b = staging.as_mut_bytes();
                    for (i, v) in n_commits.iter().take(4).enumerate() {
                        b[i * 4..i * 4 + 4]
                            .copy_from_slice(&((*v).min(block_len) as u32).to_le_bytes());
                    }
                    self.rt.memcpy_htod_async(
                        ctrl as *mut std::ffi::c_void,
                        staging.as_ptr().cast::<std::ffi::c_void>(),
                        16,
                        restore_stream_handle,
                    )?;
                    sr.inflight = true;
                    if rotate {
                        sr.toggle = !sr.toggle;
                    }
                }
                if !self.spec_restore.as_ref().unwrap().graphs.contains_key(&key) {
                    self.capture_spec_restore_graph(c, block_len, buf, use_aux)?;
                }
                if let Some(exec) = self.spec_restore.as_ref().unwrap().graphs.get(&key) {
                    exec.launch_raw(restore_stream_handle)?;
                }
                self.spec_restore.as_mut().unwrap().replays += 1;
                if use_aux {
                    let done_h = self.restore_done_event.as_ref().unwrap().handle();
                    self.rt.event_record(done_h, restore_stream_handle)?;
                    self.restore_pending.store(true, Ordering::Release);
                }
                return Ok(());
            }
            // seen == 1: fall through to the eager burst below.
        }

        // Order aux_stream strictly after any prior self.stream work before
        // running the eager restore kernels.
        if use_aux {
            let aux_h = self.aux_stream.as_ref().unwrap().handle();
            let fork_h = self.fork_event.as_ref().unwrap().handle();
            self.rt.event_record(fork_h, self.stream.handle())?;
            self.rt.stream_wait_event(aux_h, fork_h, 0)?;
        }
        let restore_stream_handle = if use_aux {
            self.aux_stream.as_ref().unwrap().handle()
        } else {
            self.stream.handle()
        };

        // ---- Wave 42C zero-replay gather: the snap7 verify already
        // wrote the FINAL state (S_block_len) straight into
        // gdn_state_all, so a sequence that committed fewer tokens gets
        // ONE copy of its snapshot slot n-1 (the 10-VGPR gather kernel).
        // n == 0 (dead slot) and n >= block_len (the direct write IS the
        // committed state) exit inside the kernel, and the host skips
        // the launch entirely when every sequence commits the full
        // block: ZERO GDN restore launches. ----
        let mut n4 = [0u32; 4];
        let mut any_gather = false;
        for (i, v) in n_commits.iter().take(c).enumerate() {
            let n = (*v).min(block_len) as u32;
            n4[i] = n;
            any_gather |= n > 0 && (*v) < block_len;
        }
        if any_gather && !self.zero_copy_gdn_restore {
            if crate::forward_plan::w90_gdn_fp16snap_default() {
                if let Some(sr) = self.spec_restore.as_mut() {
                    if sr.inflight && !rotate {
                        sr.inflight = false;
                        if self.restore_pending.load(Ordering::Acquire) {
                            if let Some(aux) = self.aux_stream.as_ref() {
                                aux.synchronize()?;
                            }
                            self.restore_pending.store(false, Ordering::Release);
                        } else {
                            self.stream.synchronize()?;
                        }
                    }
                }
                let ctrl = {
                    let sr = self.spec_restore.as_ref().ok_or_else(|| {
                        RuntimeError::Backend("restore_spec_state needs spec_restore".to_owned())
                    })?;
                    if buf {
                        sr.ctrl_b
                    } else {
                        sr.ctrl
                    }
                };
                {
                    let sr = self.spec_restore.as_mut().unwrap();
                    let staging = if buf {
                        sr.staging_b.as_mut().unwrap()
                    } else {
                        &mut sr.staging
                    };
                    let b = staging.as_mut_bytes();
                    for (i, v) in n_commits.iter().take(4).enumerate() {
                        b[i * 4..i * 4 + 4]
                            .copy_from_slice(&((*v).min(block_len) as u32).to_le_bytes());
                    }
                    self.rt.memcpy_htod_async(
                        ctrl as *mut std::ffi::c_void,
                        staging.as_ptr().cast::<std::ffi::c_void>(),
                        16,
                        restore_stream_handle,
                    )?;
                    sr.inflight = true;
                }
                let f = self
                    .kernels
                    .kernel("ferrite_w90_gdn_spec_restore_state_fp16snap")
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                let state_grid_y = if c == 1 { 8 } else { 4 };
                let mut a = KernelArgs::new();
                a.push(s.gdn_state_snaps)
                    .push(self.arena.slice_device_ptr(&exact.gdn_state_all))
                    .push(ctrl)
                    .push(state_el)
                    .push(((block_len as u64) - 1) * n_gdn * state_el)
                    .push(carved_ns)
                    .push(n_gdn as u32)
                    .push(block_len as u32);
                launch_kernel(
                    f,
                    [n_gdn as u32, state_grid_y, c as u32],
                    [256, 1, 1],
                    0,
                    restore_stream_handle,
                    &mut a,
                )?;
            } else {
                let f = self
                    .kernels
                    .kernel("ferrite_gdn_recurrent_exact_commit")
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                let mut a = KernelArgs::new();
                a.push(s.gdn_state_snaps)
                    .push(self.arena.slice_device_ptr(&exact.gdn_state_all))
                    .push(state_el)
                    .push(((block_len as u64) - 1) * n_gdn * state_el) // seq_region_el
                    .push(carved_ns)
                    .push(n_gdn as u32)
                    .push(block_len as u32)
                    .push(n4[0])
                    .push(n4[1])
                    .push(n4[2])
                    .push(n4[3]);
                launch_kernel(
                    f,
                    [n_gdn as u32, 1, s.c_seqs as u32],
                    [256, 1, 1],
                    0,
                    restore_stream_handle,
                    &mut a,
                )?;
            }
        }

        // ---- Conv histories: the snapshot gather (chain = ONE contiguous
        // copy; multi-seq = the strided per-seq gather). Sequences with
        // n_commit >= block_len skip (the conv kernel rolled the committed
        // state in place); n_commit == 0 skips as well. ----
        let conv_needed: Vec<usize> = n_commits
            .iter()
            .enumerate()
            .take(c)
            .filter(|(_, v)| **v > 0 && **v < block_len)
            .map(|(i, _)| i)
            .collect();
        if !conv_needed.is_empty() {
            if s.conv_region == 0 {
                // Chain mode (Wave 32A): ONE contiguous copy per plane.
                let n_commit = n_commits[0];
                self.d2d_copy_bf16_on_stream(
                    self.arena.slice_device_ptr(&exact.gdn_conv_state_all),
                    s.gdn_conv_snaps + (n_commit as u64 - 1) * (n_gdn * hist_el) * 2,
                    (n_gdn * hist_el) as usize,
                    restore_stream_handle,
                )?;
            } else {
                let mut n4c = [0u32; 4];
                for &i in &conv_needed {
                    n4c[i] = n_commits[i].min(block_len) as u32;
                }
                let f = self
                    .kernels
                    .kernel("ferrite_spec_state_restore_seqs")
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                let mut a = KernelArgs::new();
                a.push(s.gdn_conv_snaps)
                    .push(self.arena.slice_device_ptr(&exact.gdn_conv_state_all))
                    .push(hist_el)
                    .push(carved_ns)
                    .push(s.conv_region / 2)
                    .push(n_gdn as u32)
                    .push(block_len as u32)
                    .push(n4c[0])
                    .push(n4c[1])
                    .push(n4c[2])
                    .push(n4c[3]);
                launch_kernel(
                    f,
                    [n_gdn as u32, 1, c as u32],
                    [256, 1, 1],
                    0,
                    restore_stream_handle,
                    &mut a,
                )?;
            }
        }

        // ---- PLE conv history: gather from the pre-step snapshot + this
        // step's own gvn rows (the gvn plane is written once per step).
        // Only the sequences that rolled back need it. ----
        let pf = self
            .kernels
            .kernel("ferrite_spec_state_restore")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        for &seq in &conv_needed {
            let n_commit = n_commits[seq];
            let sq = seq as u64;
            let mut a = KernelArgs::new();
            a.push(s.ple_conv_pre + sq * s.ple_region)
                .push(
                    self.arena.slice_device_ptr(&exact.ple_gvn_bf16)
                        + sq * block_len as u64 * PLE_HN as u64 * 2,
                )
                .push(
                    self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16)
                        + sq * ple_el * 2,
                )
                .push(PLE_HN as u64)
                .push(n_commit as u32);
            launch_kernel(pf, [1, 1, 1], [256, 1, 1], 0, restore_stream_handle, &mut a)?;
        }
        if use_aux {
            let done_h = self.restore_done_event.as_ref().unwrap().handle();
            self.rt.event_record(done_h, restore_stream_handle)?;
            self.restore_pending.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Wave 97 / v0.2 — slot-mapped speculative rollback for compacted active
    /// batches (`C = 1..=4`, arbitrary subset of physical slots `0..n_seqs`):
    /// * updates `gdn_src_slots[slot]` for each `(slot, n_commit)` when
    ///   `zero_copy_gdn_restore` is enabled (including resetting to `-1` on
    ///   full accept);
    /// * early-returns with 0 GPU launches when every active slot committed
    ///   `0` or `>= block_len`;
    /// * packs `ctrl_n_by_slot[0..4]` + `flags = StepControlSlot::pack_slot_map(active_slots)`
    ///   into `spec_restore.ctrl[_b]` (100% race-free with `control_dev` under
    ///   `restore_overlap` and `prestage_step_inputs`);
    /// * launches eager `ferrite_w90_gdn_spec_restore_state_fp16snap` (or `w58`
    ///   when `!fp16snap`, only when `!zero_copy_gdn_restore`),
    ///   `ferrite_w58_spec_restore_conv`, and `ferrite_w97_spec_restore_ple_slots`
    ///   on `aux_stream` (when `restore_overlap`) or `self.stream`.
    pub fn restore_spec_state_slots(
        &mut self,
        active_slots: &[u32],
        n_commits: &[usize],
        block_len: usize,
    ) -> Result<(), RuntimeError> {
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        let Some(s) = self.spec else {
            return Err(RuntimeError::Backend(
                "restore_spec_state_slots needs enable_dflash2_spec".to_owned(),
            ));
        };
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let carved = exact.n_seqs.max(1);
        let max_c = carved.min(4);
        if active_slots.len() != n_commits.len() {
            return Err(RuntimeError::Backend(format!(
                "restore_spec_state_slots: active_slots len {} != n_commits len {}",
                active_slots.len(),
                n_commits.len()
            )));
        }
        let c = active_slots.len();
        if c == 0 || c > max_c {
            return Err(RuntimeError::Backend(format!(
                "restore_spec_state_slots: active_slots len {c} outside 1..={max_c}"
            )));
        }
        let mut seen_mask = 0u32;
        for &slot in active_slots {
            if (slot as usize) >= carved {
                return Err(RuntimeError::Backend(format!(
                    "restore_spec_state_slots: slot {slot} outside carved range 0..{}",
                    carved - 1
                )));
            }
            let bit = 1u32 << slot;
            if (seen_mask & bit) != 0 {
                return Err(RuntimeError::Backend(format!(
                    "restore_spec_state_slots: duplicate slot {slot} in {active_slots:?}"
                )));
            }
            seen_mask |= bit;
        }
        if self.zero_copy_gdn_restore {
            for (&slot_u32, &n) in active_slots.iter().zip(n_commits.iter()) {
                let slot = slot_u32 as usize;
                if n >= block_len {
                    self.gdn_src_slots[slot] = -1;
                } else if n > 0 {
                    self.gdn_src_slots[slot] = (n - 1) as i32;
                }
            }
        }
        if n_commits.iter().all(|&n| n == 0 || n >= block_len) {
            return Ok(());
        }

        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let n_gdn = (0..self.cfg_snapshot.n_layers)
            .filter(|l| l % 4 != 3)
            .count() as u64;
        let state_el = (self.gdn_n_v_heads as u64) * 128 * 128;
        let hist_el = 3 * off.conv_ch;
        let carved_ns = carved as u64;
        let gdn_all = self.arena.slice_device_ptr(&exact.gdn_state_all);
        let conv_all = self.arena.slice_device_ptr(&exact.gdn_conv_state_all);
        let ple_gvn = self.arena.slice_device_ptr(&exact.ple_gvn_bf16);
        let ple_hist = self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16);

        let use_aux = (self.restore_overlap || self.async_gdn_commit)
            && self.aux_stream.is_some()
            && self.fork_event.is_some()
            && self.restore_done_event.is_some();
        let rotate = self.async_gdn_commit;
        let buf = rotate && self.spec_restore.as_ref().is_some_and(|sr| sr.toggle);

        // Guard pinned staging overwrite when rotation is off and a previous
        // restore H2D may still be in flight.
        if let Some(sr) = self.spec_restore.as_mut() {
            if sr.inflight && !rotate {
                sr.inflight = false;
                if self.restore_pending.load(Ordering::Acquire) {
                    if let Some(aux) = self.aux_stream.as_ref() {
                        aux.synchronize()?;
                    }
                    self.restore_pending.store(false, Ordering::Release);
                } else {
                    self.stream.synchronize()?;
                }
            }
        }

        if use_aux {
            let aux_h = self.aux_stream.as_ref().unwrap().handle();
            let fork_h = self.fork_event.as_ref().unwrap().handle();
            self.rt.event_record(fork_h, self.stream.handle())?;
            self.rt.stream_wait_event(aux_h, fork_h, 0)?;
        }
        let restore_stream_handle = if use_aux {
            self.aux_stream.as_ref().unwrap().handle()
        } else {
            self.stream.handle()
        };

        // Pack `ctrl_n_by_slot[0..4]` into bytes 0..16 and `flags = pack_slot_map(active_slots)`
        // at byte offset 28 of the 64-byte `spec_restore.ctrl[_b]` slot so
        // `ferrite_w97_spec_restore_ple_slots` never races with `self.control_dev`.
        const _: () = assert!(std::mem::offset_of!(StepControlSlot, flags) == 28);
        let mut ctrl_n_by_slot = [0u32; 4];
        for (&slot_u32, &n) in active_slots.iter().zip(n_commits.iter()) {
            if n > 0 && n < block_len {
                ctrl_n_by_slot[slot_u32 as usize] = n as u32;
            }
        }
        let mut restore_ctrl = StepControlSlot::default();
        restore_ctrl.step_index = ctrl_n_by_slot[0];
        restore_ctrl.batch_tokens = ctrl_n_by_slot[1];
        restore_ctrl.num_seqs_decode = ctrl_n_by_slot[2];
        restore_ctrl.draft_window = ctrl_n_by_slot[3];
        restore_ctrl.flags = StepControlSlot::pack_slot_map(active_slots);

        let sr_ctrl = {
            let sr = self.spec_restore.as_mut().ok_or_else(|| {
                RuntimeError::Backend("restore_spec_state_slots needs spec_restore".to_owned())
            })?;
            let dev_ptr = if buf { sr.ctrl_b } else { sr.ctrl };
            let staging = if buf {
                sr.staging_b.as_mut().unwrap()
            } else {
                &mut sr.staging
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::addr_of!(restore_ctrl).cast::<u8>(),
                    staging.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of::<StepControlSlot>(),
                );
            }
            self.rt.memcpy_htod_async(
                dev_ptr as *mut std::ffi::c_void,
                staging.as_ptr().cast::<std::ffi::c_void>(),
                std::mem::size_of::<StepControlSlot>(),
                restore_stream_handle,
            )?;
            sr.inflight = true;
            if rotate {
                sr.toggle = !sr.toggle;
            }
            dev_ptr
        };

        // 1. GDN recurrent state restore (skipped when zero-copy GDN restore is active).
        if !self.zero_copy_gdn_restore {
            let state_kernel = if crate::forward_plan::w90_gdn_fp16snap_default() {
                "ferrite_w90_gdn_spec_restore_state_fp16snap"
            } else {
                "ferrite_w58_spec_restore_state"
            };
            let f_state = self
                .kernels
                .kernel(state_kernel)
                .map_err(|e| RuntimeError::Backend(e.to_string()))?;
            let mut a1 = KernelArgs::new();
            a1.push(s.gdn_state_snaps)
                .push(gdn_all)
                .push(sr_ctrl)
                .push(state_el)
                .push(((DF_BLOCK as u64) - 1) * n_gdn * state_el)
                .push(carved_ns)
                .push(n_gdn as u32)
                .push(block_len as u32);
            launch_kernel(
                f_state,
                [n_gdn as u32, 4, carved_ns as u32],
                [256, 1, 1],
                0,
                restore_stream_handle,
                &mut a1,
            )?;
        }

        // 2. GDN conv history restore (indexed by physical slot via blockIdx.z).
        let f_conv = self
            .kernels
            .kernel("ferrite_w58_spec_restore_conv")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let mut a2 = KernelArgs::new();
        a2.push(s.gdn_conv_snaps)
            .push(conv_all)
            .push(sr_ctrl)
            .push(hist_el)
            .push(carved_ns)
            .push(s.conv_region / 2)
            .push(n_gdn as u32)
            .push(block_len as u32);
        launch_kernel(
            f_conv,
            [n_gdn as u32, 2, carved_ns as u32],
            [256, 1, 1],
            0,
            restore_stream_handle,
            &mut a2,
        )?;

        // 3. PLE conv history restore (slot-mapped active lanes via `sr_ctrl->flags`).
        let f_ple = self
            .kernels
            .kernel("ferrite_w97_spec_restore_ple_slots")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let mut a3 = KernelArgs::new();
        a3.push(s.ple_conv_pre)
            .push(ple_gvn)
            .push(ple_hist)
            .push(sr_ctrl)
            .push(sr_ctrl)
            .push(PLE_HN as u64)
            .push(s.ple_region / 2)
            .push((block_len as u64) * (PLE_HN as u64))
            .push(block_len as u32);
        launch_kernel(
            f_ple,
            [1, 32, c as u32],
            [256, 1, 1],
            0,
            restore_stream_handle,
            &mut a3,
        )?;

        if use_aux {
            let done_h = self.restore_done_event.as_ref().unwrap().handle();
            self.rt.event_record(done_h, restore_stream_handle)?;
            self.restore_pending.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Wave 24B — build the live backend WITH the exact-trunk startup
    /// pieces: the compact scratch (the inject / readback planes), the
    /// [`ExactScratchLayout`] (per-layer GDN state, QSA page pools, the
    /// startup-decoded f32 norm planes), the exact RoPE tables at
    /// `cfg.rope_theta`, and the resolved bindings over the REPACKED
    /// device layout. Same gates and same zero-steady-state contract as
    /// [`Gfx1201LiveBackend::new_with_bindings`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_bindings_exact(
        rt: Arc<HipRuntime>,
        kernels: LoadedKernelTable,
        capacity_bytes: usize,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        n_seqs: usize,
        plan: &WeightUploadPlan,
        rad: Option<&RadContainer>,
    ) -> Result<Self, EngineError> {
        let qsa_pages = qsa_pages_from_env();
        Self::new_with_bindings_exact_inner(
            rt,
            kernels,
            capacity_bytes,
            cfg,
            max_t,
            n_seqs,
            qsa_pages,
            false,
            plan,
            rad,
        )
    }

    /// Wave 97 / v0.2 — build the live exact-trunk backend with a shared dynamic
    /// paged QSA KV pool (`ns_qsa = 1`, `pool_pages` physical pages shared
    /// dynamically across `n_seqs` live slots via `qsa_page_table_dev`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_bindings_exact_paged(
        rt: Arc<HipRuntime>,
        kernels: LoadedKernelTable,
        capacity_bytes: usize,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        n_seqs: usize,
        pool_pages: usize,
        plan: &WeightUploadPlan,
        rad: Option<&RadContainer>,
    ) -> Result<Self, EngineError> {
        validate_paged_kv_dtype(ferrite_kv::KvDtype::from_env())?;
        Self::new_with_bindings_exact_inner(
            rt,
            kernels,
            capacity_bytes,
            cfg,
            max_t,
            n_seqs,
            pool_pages,
            true,
            plan,
            rad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_bindings_exact_inner(
        rt: Arc<HipRuntime>,
        kernels: LoadedKernelTable,
        capacity_bytes: usize,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        n_seqs: usize,
        qsa_pages: usize,
        paged_qsa_mode: bool,
        plan: &WeightUploadPlan,
        rad: Option<&RadContainer>,
    ) -> Result<Self, EngineError> {
        select_gfx1201_device(&rt)?;
        let stream = HipStreamGuard::create(&rt)?;
        let (
            aux_stream,
            fork_event,
            join_event,
            restore_done_event,
            tap_ready_event,
            ingest_done_event,
            fork_events,
            join_events,
        ) = if rt.has_event_ops() {
            let mut fe = Vec::with_capacity(64);
            let mut je = Vec::with_capacity(64);
            for _ in 0..64 {
                fe.push(HipEventGuard::create_disable_timing(&rt)?);
                je.push(HipEventGuard::create_disable_timing(&rt)?);
            }
            (
                Some(HipStreamGuard::create(&rt)?),
                Some(HipEventGuard::create_disable_timing(&rt)?),
                Some(HipEventGuard::create_disable_timing(&rt)?),
                Some(HipEventGuard::create_disable_timing(&rt)?),
                Some(HipEventGuard::create_disable_timing(&rt)?),
                Some(HipEventGuard::create_disable_timing(&rt)?),
                fe,
                je,
            )
        } else {
            (None, None, None, None, None, None, Vec::new(), Vec::new())
        };
        let mut arena = VramArena::new(&rt, capacity_bytes)?;
        let control_dev = arena.carve_bytes(std::mem::size_of::<StepControlSlot>(), 64)?;
        let ple_dev = arena.carve_f32(PLE_INJECT_WORDS)?;
        let samples_dev =
            arena.carve_bytes(SAMPLED_TOKEN_CAPACITY * std::mem::size_of::<u32>(), 256)?;
        let scratch = ActivationScratchLayout::carve(&mut arena, cfg, max_t)
            .map_err(EngineError::Hal)?;
        let exact_scratch = if paged_qsa_mode {
            ExactScratchLayout::carve_exact_shared_paged(
                &mut arena, cfg, max_t, n_seqs, qsa_pages,
            )
            .map_err(EngineError::Hal)?
        } else {
            ExactScratchLayout::carve_exact_batched(&mut arena, cfg, max_t, n_seqs, qsa_pages)
                .map_err(EngineError::Hal)?
        };
        let carved_heads = gdn_state_heads(&scratch);
        if carved_heads != cfg.n_v_heads.max(GDN_STATE_MIN_HEADS) as u32 {
            return Err(EngineError::Backend(format!(
                "gdn_state planes hold {carved_heads} V heads but the kernel geometry expects {}",
                cfg.n_v_heads.max(GDN_STATE_MIN_HEADS)
            )));
        }
        let max_batch = max_t.max(1);
        let host_bufs = prealloc_host_buffers(&rt, cfg, max_batch);
        let (host_page_tables, host_pt_staging) = if paged_qsa_mode {
            let carved_ns = exact_scratch.n_seqs.max(1);
            let pool = exact_scratch.qsa_pool_pages;
            let pt_bytes = (carved_ns * pool * std::mem::size_of::<u32>()).max(64);
            let mut pin = PinnedHost::alloc(&rt, pt_bytes).ok();
            if let Some(p) = pin.as_mut() {
                p.as_mut_bytes().fill(0xFF);
            }
            (vec![vec![u32::MAX; pool]; carved_ns], pin)
        } else {
            (Vec::new(), None)
        };
        let weight_region = match rad {
            Some(container) => {
                let (_entries, dev_total) = compute_device_layout(container, plan)
                    .map_err(|e| EngineError::Backend(format!("device layout: {e}")))?;
                if dev_total > capacity_bytes as u64 {
                    return Err(EngineError::Backend(format!(
                        "arena capacity {capacity_bytes} B cannot hold the repacked weight stream ({dev_total} B)"
                    )));
                }
                let region = arena
                    .carve_bytes(dev_total as usize, VRAM_ALIGN as usize)
                    .map_err(|e| {
                        EngineError::Backend(format!(
                            "weight-region carve of {dev_total} B after the scratch: {e}"
                        ))
                    })?;
                region.byte_offset as u64
            }
            None => 0,
        };
        let bindings = match rad {
            Some(container) => ModelWeightBindings::from_upload_plan_with_rad(
                plan,
                container,
                arena.base_ptr() + weight_region,
                cfg.n_layers,
            ),
            None => ModelWeightBindings::from_upload_plan(plan, arena.base_ptr(), cfg.n_layers),
        }
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        arena.freeze();
        rt.counters.freeze();

        // Zero-fill BOTH scratch spans via GPU memset_async (falling back to
        // 4 MiB H2D chunks when hipMemsetAsync is unavailable), then upload the
        // startup constant tables: the exact MoE slot -> token ids and the
        // exact RoPE cos/sin planes at `cfg.rope_theta`.
        let arena_base = arena.base_ptr();
        let compact_end = scratch.slices().iter().map(|s| s.byte_offset + s.byte_len).max().unwrap_or(0);
        zero_device_span(&rt, &stream, arena_base, scratch.slices()[0].byte_offset, compact_end)?;
        let exact_end = exact_scratch.slices().iter().map(|s| s.byte_offset + s.byte_len).max().unwrap_or(0);
        zero_device_span(&rt, &stream, arena_base, exact_scratch.slices()[0].byte_offset, exact_end)?;
        // MoE slot -> token ids: [0 x top_k, 1 x top_k, ...].
        let slot_tok: Vec<u32> = (0..max_batch)
            .flat_map(|tok| std::iter::repeat(tok as u32).take(cfg.experts_top_k))
            .collect();
        rt.memcpy_htod_async(
            arena.slice_device_ptr(&exact_scratch.slot_tok_ids) as *mut std::ffi::c_void,
            slot_tok.as_ptr().cast::<std::ffi::c_void>(),
            slot_tok.len() * 4,
            stream.handle(),
        )?;
        // Exact NeoX RoPE cos/sin [QSA_ROPE_ROWS, 32] f32 at the
        // container's rope_theta (n_rot = 64 -> 32 frequencies; Wave 78A:
        // positions at or above QSA_ROPE_ROWS compute the same formula on
        // the fly in the kernel — the table only covers the bound).
        let mut rope_cos = vec![0f32; QSA_ROPE_ROWS * 32];
        let mut rope_sin = vec![0f32; QSA_ROPE_ROWS * 32];
        for pos in 0..QSA_ROPE_ROWS {
            for i in 0..32 {
                rope_cos[pos * 32 + i] = rope_cos_at(pos as u32, cfg.rope_theta, i);
                rope_sin[pos * 32 + i] = rope_sin_at(pos as u32, cfg.rope_theta, i);
            }
        }
        rt.memcpy_htod_async(
            arena.slice_device_ptr(&exact_scratch.qsa_rope_cos) as *mut std::ffi::c_void,
            bytes_of(&rope_cos).as_ptr().cast::<std::ffi::c_void>(),
            rope_cos.len() * 4,
            stream.handle(),
        )?;
        rt.memcpy_htod_async(
            arena.slice_device_ptr(&exact_scratch.qsa_rope_sin) as *mut std::ffi::c_void,
            bytes_of(&rope_sin).as_ptr().cast::<std::ffi::c_void>(),
            rope_sin.len() * 4,
            stream.handle(),
        )?;
        // The exact recurrent / qknorm kernels read F32 norm planes:
        // decode the container's bf16 planes once at startup (the
        // parity bins do the same host-side decode).
        if let Some(container) = rad {
            let n_v = cfg.n_v_heads.max(GDN_STATE_MIN_HEADS);
            let upload_f32 = |slice: &VramSlice, offset: u64, vals: &[f32]| -> Result<(), EngineError> {
                rt.memcpy_htod_async(
                    (arena.base_ptr() + slice.byte_offset as u64 + offset) as *mut std::ffi::c_void,
                    bytes_of(vals).as_ptr().cast::<std::ffi::c_void>(),
                    vals.len() * 4,
                    stream.handle(),
                )
                .map_err(EngineError::Hal)
            };
            let mut gdn_idx = 0usize;
            let mut qsa_idx = 0usize;
            for l in 0..cfg.n_layers {
                match cfg.layer_kind(l) {
                    crate::model::LayerKind::Gdn => {
                        let a_log = Self::rad_bf16_plane_f32(container, &format!("blk.{l}.ssm_a_log"))?;
                        let dt = Self::rad_bf16_plane_f32(container, &format!("blk.{l}.ssm_dt.bias"))?;
                        let norm = Self::rad_bf16_plane_f32(container, &format!("blk.{l}.ssm_norm.weight"))?;
                        upload_f32(&exact_scratch.gdn_a_log_f32, gdn_idx as u64 * n_v as u64 * 4, &a_log)?;
                        upload_f32(&exact_scratch.gdn_dt_bias_f32, gdn_idx as u64 * n_v as u64 * 4, &dt)?;
                        upload_f32(&exact_scratch.gdn_ssm_norm_f32, gdn_idx as u64 * 128 * 4, &norm)?;
                        gdn_idx += 1;
                    }
                    crate::model::LayerKind::Qsa => {
                        let qw = Self::rad_bf16_plane_f32(container, &format!("blk.{l}.attn_q_norm.weight"))?;
                        let kw = Self::rad_bf16_plane_f32(container, &format!("blk.{l}.attn_k_norm.weight"))?;
                        upload_f32(&exact_scratch.qsa_q_w_f32, qsa_idx as u64 * cfg.head_dim as u64 * 4, &qw)?;
                        upload_f32(&exact_scratch.qsa_k_w_f32, qsa_idx as u64 * cfg.head_dim as u64 * 4, &kw)?;
                        qsa_idx += 1;
                    }
                }
            }
        }
        stream.synchronize()?;
        let has_hc_enter_bcast = kernels.kernel("ferrite_w86_hc_enter_broadcast_bf16").is_ok();
        Ok(Self {
            rt,
            stream,
            aux_stream,
            fork_event,
            join_event,
            fork_events,
            join_events,
            restore_done_event,
            restore_pending: AtomicBool::new(false),
            tap_ready_event,
            ingest_done_event,
            arena,
            arena_capacity: capacity_bytes,
            weight_region,
            kernels,
            control_host: StepControlSlot::default(),
            control_pin: host_bufs.control_pin,
            control_dev,
            ple_dev,
            samples_dev,
            samples_host: vec![0u32; SAMPLED_TOKEN_CAPACITY],
            host_partial_logits: UnsafeCell::new(host_bufs.partial_logits),
            host_partial_ids: UnsafeCell::new(host_bufs.partial_ids),
            host_argmax_logits: host_bufs.argmax_logits,
            host_argmax_ids: host_bufs.argmax_ids,
            host_topk_logits: host_bufs.topk_logits,
            host_topk_ids: host_bufs.topk_ids,
            host_partials_synced: Cell::new(true),
            host_topk_synced: Cell::new(false),
            last_lm_batch_t: 0,
            host_embed_staging: host_bufs.embed_staging,
            host_qsa_staging: host_bufs.qsa_staging,
            host_moe_accum_zeros: vec![0u8; max_batch * MOE_DOWN_HIDDEN as usize * 4],
            max_batch,
            cfg_snapshot: cfg.clone(),
            n_chunks: host_bufs.n_chunks,
            vocab_size: cfg.vocab_size as u32,
            hc_count: cfg.hc_count,
            hidden_size: cfg.hidden_size,
            gdn_n_k_heads: cfg.n_k_heads as u32,
            gdn_n_v_heads: cfg.n_v_heads.max(GDN_STATE_MIN_HEADS) as u32,
            scratch: Some(scratch),
            exact_scratch: Some(exact_scratch),
            spec: None,
            spec_buf: None,
            spec_anchor_mode: true,
            spec_launch_counts: (0, 0, 0, 0),
            host_hc_q: vec![0.0f32; max_batch * cfg.hc_count * cfg.hidden_size],
            host_hc_out: vec![0.0f32; max_batch * cfg.hc_count * cfg.hidden_size],
            host_ple_e: host_bufs.ple_e,
            host_ckpt_staging: None,
            ple_prefaulted: false,
            bindings: Some(bindings),
            tapes: HashMap::new(),
            mode: AqlDispatchMode::HipStream,
            tape_packet_count: 0,
            aql_tape_replays: 0,
            hip_graphs: HashMap::new(),
            hip_graph_enabled: false,
            hip_graph_replays: 0,
            exact_graphs: HashMap::new(),
            exact_graph_lru: HashMap::new(),
            exact_graph_seen: HashMap::new(),
            exact_hip_graph: exact_hip_graph_default(),
            wide_hip_graph: wide_hip_graph_default(),
            exact_hip_graph_replays: 0,
            exact_split_graphs: HashMap::new(),
            exact_split_graph_lru: HashMap::new(),
            graph_lru_tick: 0,
            max_exact_graphs: env_usize_default("FERRITE_MAX_EXACT_GRAPHS", DEFAULT_MAX_EXACT_GRAPHS),
            max_exact_split_graphs: env_usize_default(
                "FERRITE_MAX_EXACT_SPLIT_GRAPHS",
                DEFAULT_MAX_EXACT_SPLIT_GRAPHS,
            ),
            spec_ingest_overlap: spec_ingest_overlap_default(),
            has_hc_enter_bcast,
            prestaged_qsa_ctrl: None,
            prestaged_ctrl_snapshot: None,
            aql_tape_enabled: aql_tape_default(),
            aql_concurrent: aql_concurrent_default(),
            aql_init_failed: false,
            aql_state: None,
            exact_aql_tape_replays: 0,
            w92_qsa_idx: w92_qsa_idx_default(),
            w92_qsa_usel: w92_qsa_usel_default(),
            w92_pk_moe_lowt: w92_pk_moe_lowt_default(),
            w92_moe_prefetch: w92_moe_prefetch_default(),
            spec_restore: None,
            spec_restore_graph: spec_restore_graph_default(),
            zero_copy_gdn_restore: false,
            gdn_src_slots: [-1; 4],
            graph_fork: graph_fork_default(),
            restore_overlap: restore_overlap_default(),
            mall_prefetch: mall_prefetch_default(),
            pk_moe: pk_moe_default(),
            qsa_splitkv4: qsa_splitkv4_default(),
            qsa_gqa8: qsa_gqa8_default(),
            qsa_wmma: qsa_wmma_default(),
            qsa_pair: qsa_pair_default(),
            qsa_pair_splitkv: qsa_pair_splitkv_default(),
            qsa_split_sel: qsa_split_sel_default(),
            qsa_select_1024: qsa_select_1024_default(),
            hc_pf2: hc_pf2_default(),
            moe_w84: moe_w84_default(),
            hc_nonorm: hc_nonorm_default(),
            lm_argmax_gpu: lm_argmax_gpu_default(),
            lm_topk_gpu: lm_topk_gpu_default(),
            lm_head_screened: crate::forward_plan::lm_head_screened_default(),
            w88_qsa_lds: crate::forward_plan::w88_qsa_lds_default(),
            qsa_indexer: qsa_indexer_default(qsa_pages),
            qsa_score_bucket: 0,
            qsa_sel_identity_rows: 0,
            host_positions_scratch: Vec::with_capacity(max_batch),
            async_gdn_commit: async_gdn_commit_default(),
            gdn_fast_mid: gdn_fast_mid_default(),
            batch_seqs: 1,
            seq_slot: 0,
            paged_qsa_mode,
            active_slots: [0, 1, 2, 3],
            host_page_tables,
            host_pt_staging,
            steps: 0,
        })
    }

    /// Decode one plain bf16 container plane to f32 (the exact trunk's
    /// startup norm-weight decode; the parity bins' `rad_bf16_f32` twin).
    fn rad_bf16_plane_f32(rad: &RadContainer, name: &str) -> Result<Vec<f32>, EngineError> {
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .ok_or_else(|| EngineError::Backend(format!("{name}: absent from the container")))?;
        let e = rad.entry_raw(idx);
        let bytes = rad
            .plane_bytes(rad.plane_raw(e.plane_first))
            .map_err(|e| EngineError::Backend(format!("{name}: plane bytes: {e}")))?;
        Ok(bytes
            .chunks_exact(2)
            .map(|c| decode_bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    /// Wave 24B — H2D injection of the token embeddings into the exact
    /// trunk's HC residual stream: EVERY branch of `hc_stream` carries
    /// the token's embedding row (the Qwen4 Hyper-Connections enter
    /// state; the compact inject zeroes branches 1..hc instead).
    pub fn inject_token_embeddings_hc_enter_h2d(
        &mut self,
        token_embeddings_bf16: &[&[u16]],
    ) -> Result<(), RuntimeError> {
        let _ = self.inject_token_embeddings_hc_enter_h2d_mode(token_embeddings_bf16, false)?;
        Ok(())
    }

    /// Wave 89: H2D embedding injection with optional deferred GPU broadcast.
    /// When `in_graph_bcast` is `true` and `n >= 4` (with `hidden % 256 == 0`
    /// and `ferrite_w86_hc_enter_broadcast_bf16` loaded), stages and H2Ds only
    /// `n * hidden * 2` bytes to `hc_x_bf16` and returns `Ok(true)` so the
    /// caller can launch `ferrite_w86_hc_enter_broadcast_bf16` inside the trunk
    /// HIP graph capture (before Layer 0). Otherwise behaves identically to
    /// [`inject_token_embeddings_hc_enter_h2d`] and returns `Ok(false)`.
    fn inject_token_embeddings_hc_enter_h2d_mode(
        &mut self,
        token_embeddings_bf16: &[&[u16]],
        in_graph_bcast: bool,
    ) -> Result<bool, RuntimeError> {
        let n = token_embeddings_bf16.len();
        if n > self.max_batch {
            return Err(RuntimeError::BatchTooLarge { batch: n, max_batch: self.max_batch });
        }
        let (hc, hidden) = (self.hc_count, self.hidden_size);
        let can_gpu_bcast = hidden > 0
            && hidden % 256 == 0
            && self.has_hc_enter_bcast;
        let use_gpu_bcast = can_gpu_bcast && if in_graph_bcast { n >= 4 } else { n >= 32 };
        {
            let bytes = self.host_embed_staging.as_mut_bytes();
            let words: &mut [u16] = unsafe {
                std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<u16>(), bytes.len() / 2)
            };
            if use_gpu_bcast {
                for (i, emb) in token_embeddings_bf16.iter().enumerate() {
                    if emb.len() != hidden {
                        return Err(RuntimeError::EmbedWidthMismatch {
                            index: i,
                            got: emb.len(),
                            expected: hidden,
                        });
                    }
                    words[i * hidden..(i + 1) * hidden].copy_from_slice(emb);
                }
            } else {
                let row_words = hc * hidden;
                for (i, emb) in token_embeddings_bf16.iter().enumerate() {
                    if emb.len() != hidden {
                        return Err(RuntimeError::EmbedWidthMismatch {
                            index: i,
                            got: emb.len(),
                            expected: hidden,
                        });
                    }
                    let row = &mut words[i * row_words..(i + 1) * row_words];
                    for b in row.chunks_mut(hidden) {
                        b.copy_from_slice(emb);
                    }
                }
            }
        }
        let (hc_stream_dev, hc_x_dev) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.hc_stream),
                self.arena.slice_device_ptr(&exact.hc_x_bf16),
            )
        };
        let sh = self.stream.handle();
        if use_gpu_bcast {
            let bytes = n * hidden * std::mem::size_of::<u16>();
            self.rt.memcpy_htod_async(
                hc_x_dev as *mut std::ffi::c_void,
                self.host_embed_staging.as_ptr().cast::<std::ffi::c_void>(),
                bytes,
                sh,
            )?;
            if in_graph_bcast {
                return Ok(true);
            }
            self.dispatch_hc_enter_broadcast_bf16(n)?;
        } else {
            let bytes = n * hc * hidden * std::mem::size_of::<u16>();
            self.rt.memcpy_htod_async(
                hc_stream_dev as *mut std::ffi::c_void,
                self.host_embed_staging.as_ptr().cast::<std::ffi::c_void>(),
                bytes,
                sh,
            )?;
        }
        Ok(false)
    }

    /// Wave 86 / 89: launch `ferrite_w86_hc_enter_broadcast_bf16` to replicate
    /// `exact.hc_x_bf16` `[n, hidden]` into `exact.hc_stream` `[n, hc, hidden]`.
    fn dispatch_hc_enter_broadcast_bf16(&self, n: usize) -> Result<(), RuntimeError> {
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let hc_stream_dev = self.arena.slice_device_ptr(&exact.hc_stream);
        let hc_x_dev = self.arena.slice_device_ptr(&exact.hc_x_bf16);
        let f_bcast = self
            .kernels
            .kernel("ferrite_w86_hc_enter_broadcast_bf16")
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        let mut args = KernelArgs::new();
        args.push(hc_x_dev);
        args.push(hc_stream_dev);
        args.push(self.hidden_size as u32);
        args.push(self.hc_count as u32);
        args.push(n as u32);
        launch_kernel(
            f_bcast,
            [(self.hidden_size / 256) as c_uint, n as c_uint, 1],
            [32, 1, 1],
            0,
            self.stream.handle(),
            &mut args,
        )?;
        Ok(())
    }

    /// Dispatch the GPU steps of one exact tape with the exact packer
    /// (no AQL tape recording: the exact trunk is the closed-loop
    /// runner's tape, one launch per step). `skip`/`take` window the TAPE
    /// STEPS (host steps included); `count_spec` accumulates the per-phase
    /// multi-seq spec launch counters read by `dflash2_spec_launch_counts`.
    fn dispatch_exact_steps(
        &mut self,
        t_tokens: usize,
        plan: &DecodeGraphPlan,
        skip: usize,
        take: Option<usize>,
        count_spec: bool,
    ) -> Result<usize, EngineError> {
        self.dispatch_exact_steps_with_fork(t_tokens, plan, skip, take, count_spec, true)
    }

    fn dispatch_exact_steps_with_fork(
        &mut self,
        t_tokens: usize,
        plan: &DecodeGraphPlan,
        skip: usize,
        take: Option<usize>,
        count_spec: bool,
        allow_fork: bool,
    ) -> Result<usize, EngineError> {
        let mut target = ExactEmitTarget::HipStream(&self.kernels);
        let (launches, spec_inc) =
            self.emit_exact_steps(t_tokens, plan, skip, take, count_spec, allow_fork, &mut target)?;
        if count_spec {
            self.spec_launch_counts.0 += spec_inc.0;
            self.spec_launch_counts.1 += spec_inc.1;
            self.spec_launch_counts.2 += spec_inc.2;
            self.spec_launch_counts.3 += spec_inc.3;
        }
        Ok(launches)
    }

    fn emit_exact_steps(
        &self,
        t_tokens: usize,
        plan: &DecodeGraphPlan,
        skip: usize,
        take: Option<usize>,
        count_spec: bool,
        allow_fork: bool,
        target: &mut ExactEmitTarget<'_>,
    ) -> Result<(usize, (u32, u32, u32, u32)), EngineError> {
        let exact = self.exact_scratch.as_ref().ok_or_else(|| {
            EngineError::Backend("exact trunk needs new_with_bindings_exact".to_owned())
        })?;
        let bindings = self.bindings.as_ref().ok_or_else(|| {
            EngineError::Backend("exact trunk needs resolved bindings".to_owned())
        })?;
        let c = self.batch_seqs.clamp(1, 4);
        let tok_per_seq = (t_tokens / c).max(1);
        let ctx = ExactStepCtx {
            control_dev: self.arena.slice_device_ptr(&self.control_dev),
            arena_base: self.arena.base_ptr(),
            batch_t: t_tokens,
            cfg: &self.cfg_snapshot,
            gdn_n_v_heads: self.gdn_n_v_heads,
            n_seqs: self.batch_seqs,
            seq: 0,
            state_seq: self.seq_slot,
            spec: self.spec_pack(),
            spec_block: if self.paged_qsa_mode {
                if self.spec_anchor_mode || c > 1 {
                    tok_per_seq as u32
                } else {
                    0
                }
            } else if self.spec.is_some() && self.spec_anchor_mode && self.batch_seqs > 1 {
                DF_BLOCK as u32
            } else {
                0
            },
            pk_moe: self.pk_moe || self.w92_pk_moe_lowt,
        };
        let off = exact_offsets(&self.cfg_snapshot, self.gdn_n_v_heads);
        let tokens = exact_token_indices(plan);
        // Wave 38B: multi-seq speculative verify mode (spec bound + C > 1).
        // Wave 41C: only in anchor-replay mode — prefill-capture dispatches
        // as a plain chain prefill per sequence.
        // Wave 97: disabled in `paged_qsa_mode`, which uses unified `ferrite_w97_*`
        // slot-mapped kernels for all `C = 1..=4`.
        let spec_ms = !self.paged_qsa_mode
            && self.spec.is_some()
            && self.spec_anchor_mode
            && self.batch_seqs > 1;
        let mut launches = 0usize;
        let mut spec_inc = (0u32, 0u32, 0u32, 0u32);
        // The span window counts TAPE STEPS (host steps included), so a
        // skipped trailing conv step still consumes its ordinal.
        let end = take.map_or(plan.steps.len(), |n| (skip + n).min(plan.steps.len()));
        // Wave 30B: conv-collapse state — the batched tape carries C
        // per-token conv steps per GDN layer; the FIRST step of the group
        // carries the ONE multiseq launch (grid.z = batch_seqs) and the
        // remaining C-1 steps skip.
        let mut in_conv_group = false;
        // Wave 69A: multi-stream fork/join inside capture (and matching
        // eager dispatches) for independent branches:
        //   1. FFN: ExactRouter..ExactMoeDown (main) vs ExactShexp* (aux)
        //   2. QSA: ExactQsaQgProj (main) vs ExactQsaKProj+ExactQsaVProj (aux)
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ExactForkBranch {
            None,
            Ffn,
            Qsa,
        }
        let fork_avail = allow_fork
            && matches!(target, ExactEmitTarget::HipStream(..))
            && self.graph_fork
            && (t_tokens < 256 || graph_fork_wide_default())
            && self.aux_stream.is_some()
            && !self.fork_events.is_empty()
            && !self.join_events.is_empty()
            && !take.is_some_and(|n| n <= 1);
        let mut fork_branch = ExactForkBranch::None;
        let mut fork_site = 0usize;
        let emit_one = |target: &mut ExactEmitTarget<'_>,
                        stream_h: *mut std::ffi::c_void,
                        kernel: &'static str,
                        phase: PlanPhase,
                        layer: Option<usize>,
                        grid: [c_uint; 3],
                        block: [c_uint; 3],
                        lds: usize,
                        mut args: KernelArgs|
         -> Result<(), EngineError> {
            match target {
                ExactEmitTarget::HipStream(kernels) => {
                    let func = kernels.kernel(kernel)?;
                    launch_kernel(func, grid, block, lds, stream_h, &mut args)?;
                }
                ExactEmitTarget::AqlRecord(out) => {
                    out.push(RecordedExactStep {
                        kernel,
                        phase,
                        layer,
                        grid,
                        block,
                        lds,
                        args,
                        barrier: true,
                    });
                }
            }
            Ok(())
        };
        for step in plan.steps.iter().skip(skip).take(end.saturating_sub(skip)) {
            // Wave 27A: the PLE gather H2D is a host step — the runner
            // queues the CPU gather + the ple_e_bf16 copy ahead of this
            // tape; the tape's five GPU PLE launches dispatch normally.
            if step.phase == PlanPhase::ExactPleGatherH2d {
                continue;
            }
            if fork_avail {
                let main_h = self.stream.handle();
                let aux_h = self.aux_stream.as_ref().unwrap().handle();
                let should_join = match fork_branch {
                    ExactForkBranch::Ffn => matches!(
                        step.phase,
                        PlanPhase::ExactHcWriteFfn | PlanPhase::ExactHcWriteF32AndGroupedRmsnorm
                    ),
                    ExactForkBranch::Qsa => step.phase == PlanPhase::ExactQsaQkNormRopeKv,
                    ExactForkBranch::None => false,
                };
                if should_join {
                    let join_h = self.join_events[fork_site % self.join_events.len()].handle();
                    self.rt.event_record(join_h, aux_h)?;
                    self.rt.stream_wait_event(main_h, join_h, 0)?;
                    fork_branch = ExactForkBranch::None;
                    fork_site += 1;
                }
                if fork_branch == ExactForkBranch::None {
                    if step.phase == PlanPhase::ExactRouter {
                        let fork_h = self.fork_events[fork_site % self.fork_events.len()].handle();
                        self.rt.event_record(fork_h, main_h)?;
                        self.rt.stream_wait_event(aux_h, fork_h, 0)?;
                        fork_branch = ExactForkBranch::Ffn;
                    } else if step.phase == PlanPhase::ExactQsaQgProj {
                        let fork_h = self.fork_events[fork_site % self.fork_events.len()].handle();
                        self.rt.event_record(fork_h, main_h)?;
                        self.rt.stream_wait_event(aux_h, fork_h, 0)?;
                        fork_branch = ExactForkBranch::Qsa;
                    }
                }
            }
            let launch_stream = match fork_branch {
                ExactForkBranch::Ffn
                    if matches!(
                        step.phase,
                        PlanPhase::ExactShexpGate
                            | PlanPhase::ExactShexpGateUp
                            | PlanPhase::ExactShexpDown
                    ) =>
                {
                    self.aux_stream.as_ref().unwrap().handle()
                }
                ExactForkBranch::Qsa
                    if matches!(
                        step.phase,
                        PlanPhase::ExactQsaKProj | PlanPhase::ExactQsaVProj
                    ) =>
                {
                    self.aux_stream.as_ref().unwrap().handle()
                }
                _ => self.stream.handle(),
            };
            if spec_ms && is_exact_spec_per_seq_phase(step.phase) {
                let parallel = matches!(
                    step.phase,
                    PlanPhase::ExactGdnRecurrent
                        | PlanPhase::ExactGdnConv
                        | PlanPhase::ExactQsaQkNormRopeKv
                        | PlanPhase::ExactQsaAttn
                );
                let qsa_parallel = parallel
                    && matches!(
                        step.phase,
                        PlanPhase::ExactQsaQkNormRopeKv | PlanPhase::ExactQsaAttn
                    );
                let reps = if parallel { 1 } else { self.batch_seqs };
                for s in 0..reps {
                    let mut ctx_seq = ctx;
                    ctx_seq.n_seqs = if qsa_parallel { self.batch_seqs } else { 1 };
                    ctx_seq.seq = if parallel { 0 } else { (s * DF_BLOCK) as u32 };
                    ctx_seq.state_seq = if parallel { 0 } else { s as u32 };
                    let wave48a_e32 = step.kernel == "ferrite_gdn_recurrent_exact_spec";
                    let kernel = if qsa_parallel {
                        exact_multiseq_kernel(step.phase, step.kernel).expect("QSA multiseq companion")
                    } else if wave48a_e32 {
                        "ferrite_gdn_recurrent_exact_spec_e32"
                    } else {
                        manifest_kernel_name(step.kernel)
                    };
                    let mut geo = step.clone();
                    if wave48a_e32 {
                        geo.kernel = "ferrite_gdn_recurrent_exact_spec_e32";
                    }
                    let (mut grid, blk, lds) =
                        exact_dispatch_geometry(&geo, DF_BLOCK, self.gdn_n_v_heads, &off, 1);
                    if parallel {
                        grid[2] = self.batch_seqs as c_uint;
                    }
                    let mut args = KernelArgs::new();
                    pack_exact_args(&mut args, step, &ctx_seq, exact, bindings, &off, 0);
                    emit_one(
                        target,
                        launch_stream,
                        kernel,
                        step.phase,
                        step.layer,
                        grid,
                        blk,
                        lds,
                        args,
                    )?;
                    launches += 1;
                    if count_spec && spec_ms {
                        match step.phase {
                            PlanPhase::ExactGdnConv => spec_inc.0 += 1,
                            PlanPhase::ExactGdnRecurrent => spec_inc.1 += 1,
                            PlanPhase::ExactQsaQkNormRopeKv => spec_inc.2 += 1,
                            PlanPhase::ExactQsaAttn => spec_inc.3 += 1,
                            _ => {}
                        }
                    }
                }
                continue;
            }
            if self.paged_qsa_mode {
                if step.phase == PlanPhase::ExactPleConvInject && (self.spec_anchor_mode || c > 1) {
                    let mut step_eff = step.clone();
                    step_eff.kernel = "ferrite_w97_ple_conv_inject_bf16_spec_batched";
                    let (grid, block, lds) = exact_dispatch_geometry(
                        &step_eff,
                        t_tokens,
                        self.gdn_n_v_heads,
                        &off,
                        c,
                    );
                    let mut args = KernelArgs::new();
                    pack_exact_args(&mut args, &step_eff, &ctx, exact, bindings, &off, 0);
                    emit_one(
                        target,
                        launch_stream,
                        step_eff.kernel,
                        step.phase,
                        step.layer,
                        grid,
                        block,
                        lds,
                        args,
                    )?;
                    launches += 1;
                    continue;
                }
                if !self.spec_anchor_mode && c > 1 {
                    if matches!(step.phase, PlanPhase::ExactGdnConv | PlanPhase::ExactGdnNormGate) {
                        continue;
                    }
                    if step.phase == PlanPhase::ExactGdnRecurrent {
                        let mut step_eff = step.clone();
                        step_eff.kernel = if crate::forward_plan::w90_gdn_fp16snap_default() {
                            "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
                        } else {
                            "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
                        };
                        let (grid, block, lds) = exact_dispatch_geometry(
                            &step_eff,
                            t_tokens,
                            self.gdn_n_v_heads,
                            &off,
                            c,
                        );
                        let mut args = KernelArgs::new();
                        pack_exact_args(&mut args, &step_eff, &ctx, exact, bindings, &off, 0);
                        emit_one(
                            target,
                            launch_stream,
                            step_eff.kernel,
                            step.phase,
                            step.layer,
                            grid,
                            block,
                            lds,
                            args,
                        )?;
                        launches += 1;
                        continue;
                    }
                }
            }
            let ms = !self.paged_qsa_mode && exact_step_uses_multiseq(step, self.batch_seqs);
            if step.phase == PlanPhase::ExactGdnConv {
                if ms && in_conv_group {
                    continue;
                }
                in_conv_group = ms;
            } else {
                in_conv_group = false;
            }
            if matches!(step.phase, PlanPhase::ExactQsaAttn | PlanPhase::ExactQsaIdxKeyOnly) {
                if !(self.qsa_indexer && (self.paged_qsa_mode || self.batch_seqs == 1)) {
                    if step.phase == PlanPhase::ExactQsaIdxKeyOnly {
                        continue;
                    }
                } else {
                    let layer_idx = step.layer.expect("QSA layer");
                    let qsa_idx = (layer_idx / 4) as u64;
                    let qsa_w = bindings.layers[layer_idx].qsa.expect("QSA bindings");
                    let carved_ns = exact.n_seqs.max(1) as u64;
                    let max_pages = exact.qsa_pages.max(1) as u32;
                    let arena_base = ctx.arena_base;
                    let tail_k_dev = if self.paged_qsa_mode {
                        arena_base
                            + exact.qsa_idx_tail_k_all.byte_offset as u64
                            + qsa_idx * carved_ns * (16 * 128 * 2)
                    } else {
                        let slot_idx = qsa_idx * carved_ns + self.seq_slot as u64;
                        arena_base
                            + exact.qsa_idx_tail_k_all.byte_offset as u64
                            + slot_idx * (16 * 128 * 2)
                    };
                    let blk_k_dev = if self.paged_qsa_mode {
                        arena_base
                            + exact.qsa_idx_blk_k_all.byte_offset as u64
                            + qsa_idx * (max_pages as u64) * (128 * 2)
                    } else {
                        let slot_idx = qsa_idx * carved_ns + self.seq_slot as u64;
                        arena_base
                            + exact.qsa_idx_blk_k_all.byte_offset as u64
                            + slot_idx * (max_pages as u64) * (128 * 2)
                    };
                    let pt_dev = arena_base + exact.qsa_page_table_dev.byte_offset as u64;
                    let pt_stride = max_pages;
                    let qk_dev = arena_base + exact.qsa_idx_qk_bf16.byte_offset as u64;
                    let q_out_dev = arena_base + exact.qsa_idx_q_bf16.byte_offset as u64;
                    let scores_dev = arena_base + exact.qsa_idx_scores_f32.byte_offset as u64;
                    let hc_x_dev = arena_base + exact.hc_x_bf16.byte_offset as u64;
                    let cos_dev = arena_base + exact.qsa_rope_cos.byte_offset as u64;
                    let sin_dev = arena_base + exact.qsa_rope_sin.byte_offset as u64;
                    let pos_dev = arena_base + exact.qsa_positions.byte_offset as u64;
                    let sel_dev = arena_base + exact.qsa_selected_pages.byte_offset as u64;
                    let nsel_dev = arena_base + exact.qsa_num_sel_pages.byte_offset as u64;
                    let in_dim = self.cfg_snapshot.hidden_size as u32;
                    let qk_dim = 640u32;
                    let rope_theta = self.cfg_snapshot.rope_theta;
                    let eps = 1e-6f32;

                    // 1. Project qsa_qk = hc_x_bf16 @ blk.N.qsa_qk^T -> [T, 640] bf16
                    let mut a_proj = KernelArgs::new();
                    a_proj.push(hc_x_dev);
                    a_proj.push(qsa_w.qsa_qk);
                    a_proj.push(qk_dev);
                    a_proj.push(in_dim);
                    a_proj.push(qk_dim);
                    a_proj.push(t_tokens as u32);
                    if t_tokens >= 128 {
                        let gx_proj = qk_dim.div_ceil(32);
                        let gy_proj = cliff_pad((t_tokens as u32).div_ceil(64), gx_proj as u64 * 4);
                        emit_one(
                            target,
                            launch_stream,
                            "ferrite_w83_qsa_qk_proj_bf16_wmma_t64",
                            PlanPhase::ExactQsaAttn,
                            step.layer,
                            [gx_proj, gy_proj, 1],
                            [128, 1, 1],
                            0,
                            a_proj,
                        )?;
                    } else {
                        let gx_proj = qk_dim.div_ceil(16);
                        let gy_proj = cliff_pad((t_tokens as u32).div_ceil(16), gx_proj as u64 * 4);
                        emit_one(
                            target,
                            launch_stream,
                            "ferrite_qsa_qk_proj_bf16_wmma",
                            PlanPhase::ExactQsaAttn,
                            step.layer,
                            [gx_proj, gy_proj, 1],
                            [128, 1, 1],
                            0,
                            a_proj,
                        )?;
                    }
                    launches += 1;

                    // 2. Stream raw_k into 16-slot ring + emit completing block keys.
                    if self.paged_qsa_mode {
                        let mut a_bkey = KernelArgs::new();
                        a_bkey.push(qk_dev);
                        a_bkey.push(qsa_w.qsa_k_norm);
                        a_bkey.push(cos_dev);
                        a_bkey.push(sin_dev);
                        a_bkey.push(pos_dev);
                        a_bkey.push(tail_k_dev);
                        a_bkey.push(blk_k_dev);
                        a_bkey.push(pt_dev);
                        a_bkey.push(ctx.control_dev);
                        a_bkey.push(pt_stride);
                        a_bkey.push(tok_per_seq as u32);
                        a_bkey.push(max_pages);
                        a_bkey.push(rope_theta);
                        a_bkey.push(eps);
                        let gx_bkey = if c == 1 && tok_per_seq >= 16 {
                            cliff_pad((tok_per_seq as c_uint).div_ceil(4) + 1, 4)
                        } else {
                            1
                        };
                        emit_one(
                            target,
                            launch_stream,
                            "ferrite_w97_qsa_index_bkey_update_paged_bf16",
                            PlanPhase::ExactQsaAttn,
                            step.layer,
                            [gx_bkey, c as c_uint, 1],
                            [128, 1, 1],
                            0,
                            a_bkey,
                        )?;
                    } else {
                        let mut a_bkey = KernelArgs::new();
                        a_bkey.push(qk_dev);
                        a_bkey.push(qsa_w.qsa_k_norm);
                        a_bkey.push(cos_dev);
                        a_bkey.push(sin_dev);
                        a_bkey.push(pos_dev);
                        a_bkey.push(tail_k_dev);
                        a_bkey.push(blk_k_dev);
                        a_bkey.push(t_tokens as u32);
                        a_bkey.push(max_pages);
                        a_bkey.push(rope_theta);
                        a_bkey.push(eps);
                        let gx_bkey = if t_tokens >= 16 {
                            cliff_pad((t_tokens as c_uint).div_ceil(4) + 1, 4)
                        } else {
                            1
                        };
                        emit_one(
                            target,
                            launch_stream,
                            "ferrite_qsa_index_bkey_update_bf16",
                            PlanPhase::ExactQsaAttn,
                            step.layer,
                            [gx_bkey, 1, 1],
                            [128, 1, 1],
                            0,
                            a_bkey,
                        )?;
                    }
                    launches += 1;

                    if step.phase == PlanPhase::ExactQsaIdxKeyOnly {
                        continue;
                    }

                    // 3. Above 2048 tokens: Q norm+RoPE -> windowed WMMA block score ->
                    //    exact top-512 select (including Wave 92 180K indexer kernels).
                    if self.qsa_score_bucket > 0 {
                        let mut a_qn = KernelArgs::new();
                        a_qn.push(qk_dev);
                        a_qn.push(qsa_w.qsa_q_norm);
                        a_qn.push(cos_dev);
                        a_qn.push(sin_dev);
                        a_qn.push(pos_dev);
                        a_qn.push(q_out_dev);
                        a_qn.push(rope_theta);
                        a_qn.push(eps);
                        emit_one(
                            target,
                            launch_stream,
                            "ferrite_qsa_index_qnorm_rope_bf16",
                            PlanPhase::ExactQsaAttn,
                            step.layer,
                            [t_tokens as c_uint, 4, 1],
                            [32, 1, 1],
                            0,
                            a_qn,
                        )?;
                        launches += 1;

                        let score_stride = self.qsa_score_bucket.min(max_pages).max(1);
                        let tiles = score_stride.div_ceil(16);
                        let emit_select = |target: &mut ExactEmitTarget<'_>,
                                           launches: &mut usize,
                                           pos_win: u64,
                                           sel_win: u64,
                                           nsel_win: u64,
                                           win_t: usize|
                         -> Result<(), EngineError> {
                            let use_w92_chunk_640k = self.w92_qsa_idx
                                && std::env::var("FERRITE_W92_QSA_CHUNK_640K").as_deref() == Ok("1")
                                && win_t <= 16
                                && score_stride > 65536
                                && exact.qsa_sel_scratch.byte_len >= 2_097_152;
                            if use_w92_chunk_640k {
                                let n_chunks = (score_stride.div_ceil(8192)).clamp(8, 32) as u32;
                                let chunk_ids_dev =
                                    arena_base + exact.qsa_sel_scratch.byte_offset as u64;
                                let chunk_scores_dev = chunk_ids_dev + 1_048_576;
                                let mut a_chunk = KernelArgs::new();
                                a_chunk.push(scores_dev);
                                a_chunk.push(score_stride);
                                a_chunk.push(pos_win);
                                a_chunk.push(win_t as u32);
                                a_chunk.push(chunk_ids_dev);
                                a_chunk.push(chunk_scores_dev);
                                a_chunk.push(n_chunks);
                                a_chunk.push(512u32);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w92_qsa_select_chunk_top512",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [n_chunks, win_t as c_uint, 1],
                                    [1024, 1, 1],
                                    0,
                                    a_chunk,
                                )?;
                                *launches += 1;

                                let mut a_mrg = KernelArgs::new();
                                a_mrg.push(chunk_ids_dev);
                                a_mrg.push(chunk_scores_dev);
                                a_mrg.push(pos_win);
                                a_mrg.push(sel_win);
                                a_mrg.push(nsel_win);
                                a_mrg.push(n_chunks);
                                a_mrg.push(512u32);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w92_qsa_select_merge_top512",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [win_t as c_uint, 1, 1],
                                    [256, 1, 1],
                                    0,
                                    a_mrg,
                                )?;
                                *launches += 1;
                            } else if self.w92_qsa_idx && score_stride > 8192 {
                                // Suite 19A triage: `ferrite_w92_qsa_select_wide_sampled` (2.40x)
                                // wins across all `win_t >= 1` with 1 launch and zero merge.
                                let mut a_sel = KernelArgs::new();
                                a_sel.push(scores_dev);
                                a_sel.push(pos_win);
                                a_sel.push(sel_win);
                                a_sel.push(nsel_win);
                                a_sel.push(score_stride);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w92_qsa_select_wide_sampled",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [win_t as c_uint, 1, 1],
                                    [1024, 1, 1],
                                    0,
                                    a_sel,
                                )?;
                                *launches += 1;
                            } else if self.qsa_split_sel && win_t <= 16 && score_stride > 2048 {
                                let sel_base =
                                    arena_base + exact.qsa_sel_scratch.byte_offset as u64;
                                let c_ids = sel_base;
                                let c_sc = sel_base + 262_144;
                                let c_cnt = sel_base + 524_288;
                                let n_chunks = 8u32;
                                let mut a_loc = KernelArgs::new();
                                a_loc.push(scores_dev);
                                a_loc.push(pos_win);
                                a_loc.push(c_ids);
                                a_loc.push(c_sc);
                                a_loc.push(c_cnt);
                                a_loc.push(score_stride);
                                a_loc.push(n_chunks);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w83_qsa_select_top512_local",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [n_chunks, win_t as c_uint, 1],
                                    [256, 1, 1],
                                    0,
                                    a_loc,
                                )?;
                                *launches += 1;

                                let mut a_mrg = KernelArgs::new();
                                a_mrg.push(c_ids);
                                a_mrg.push(c_sc);
                                a_mrg.push(c_cnt);
                                a_mrg.push(pos_win);
                                a_mrg.push(sel_win);
                                a_mrg.push(nsel_win);
                                a_mrg.push(n_chunks);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w83_qsa_select_top512_merge",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [win_t as c_uint, 1, 1],
                                    [256, 1, 1],
                                    0,
                                    a_mrg,
                                )?;
                                *launches += 1;
                            } else if self.qsa_select_1024 {
                                let mut a_sel = KernelArgs::new();
                                a_sel.push(scores_dev);
                                a_sel.push(pos_win);
                                a_sel.push(sel_win);
                                a_sel.push(nsel_win);
                                a_sel.push(score_stride);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_w84_qsa_select_top512_1024",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [win_t as c_uint, 1, 1],
                                    [1024, 1, 1],
                                    0,
                                    a_sel,
                                )?;
                                *launches += 1;
                            } else {
                                let mut a_sel = KernelArgs::new();
                                a_sel.push(scores_dev);
                                a_sel.push(pos_win);
                                a_sel.push(sel_win);
                                a_sel.push(nsel_win);
                                a_sel.push(score_stride);
                                emit_one(
                                    target,
                                    launch_stream,
                                    "ferrite_qsa_select_top512",
                                    PlanPhase::ExactQsaAttn,
                                    step.layer,
                                    [win_t as c_uint, 1, 1],
                                    [256, 1, 1],
                                    0,
                                    a_sel,
                                )?;
                                *launches += 1;
                            }
                            Ok(())
                        };

                        if self.paged_qsa_mode && c >= 2 {
                            let max_rows_in_scores =
                                exact.qsa_idx_scores_f32.byte_len / (score_stride as usize * 4);
                            if t_tokens > max_rows_in_scores {
                                return Err(EngineError::Backend(format!(
                                    "paged QSA batched indexer: T={t_tokens} exceeds qsa_idx_scores_f32 row capacity {max_rows_in_scores} at score_stride={score_stride}"
                                )));
                            }
                            let qt = (tok_per_seq as u32).div_ceil(16);
                            let tpw = (tiles.saturating_mul(qt * c as u32).div_ceil(4096)).max(4);
                            let gx = tiles.div_ceil(tpw * 4).max(1);
                            let mut a_sc = KernelArgs::new();
                            a_sc.push(q_out_dev);
                            a_sc.push(blk_k_dev);
                            a_sc.push(pos_dev);
                            a_sc.push(scores_dev);
                            a_sc.push(pt_dev);
                            a_sc.push(ctx.control_dev);
                            a_sc.push(pt_stride);
                            a_sc.push(score_stride);
                            a_sc.push(tok_per_seq as u32);
                            a_sc.push(tpw);
                            emit_one(
                                target,
                                launch_stream,
                                "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
                                PlanPhase::ExactQsaAttn,
                                step.layer,
                                [gx, cliff_pad(qt, gx as u64 * 4), c as c_uint],
                                [128, 1, 1],
                                0,
                                a_sc,
                            )?;
                            launches += 1;
                            emit_select(target, &mut launches, pos_dev, sel_dev, nsel_dev, t_tokens)?;
                        } else {
                            let win_max = (exact.qsa_idx_scores_f32.byte_len
                                / (score_stride as usize * 4))
                                .clamp(1, t_tokens);
                            let mut t_off = 0usize;
                            while t_off < t_tokens {
                                let win_t = (t_tokens - t_off).min(win_max);
                                let qt = (win_t as u32).div_ceil(16);
                                let tpw = (tiles.saturating_mul(qt).div_ceil(4096)).max(4);
                                let q_win = q_out_dev + (t_off as u64) * 512 * 2;
                                let pos_win = pos_dev + (t_off as u64) * 4;
                                let sel_win = sel_dev + (t_off as u64) * 512 * 4;
                                let nsel_win = nsel_dev + (t_off as u64) * 4;
                                let gx = tiles.div_ceil(tpw * 4).max(1);

                                if self.paged_qsa_mode {
                                    let mut a_sc = KernelArgs::new();
                                    a_sc.push(q_win);
                                    a_sc.push(blk_k_dev);
                                    a_sc.push(pos_win);
                                    a_sc.push(scores_dev);
                                    a_sc.push(pt_dev);
                                    a_sc.push(ctx.control_dev);
                                    a_sc.push(pt_stride);
                                    a_sc.push(score_stride);
                                    a_sc.push(win_t as u32);
                                    a_sc.push(tpw);
                                    emit_one(
                                        target,
                                        launch_stream,
                                        "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
                                        PlanPhase::ExactQsaAttn,
                                        step.layer,
                                        [gx, cliff_pad(qt, gx as u64 * 4), 1],
                                        [128, 1, 1],
                                        0,
                                        a_sc,
                                    )?;
                                } else {
                                    let mut a_sc = KernelArgs::new();
                                    a_sc.push(q_win);
                                    a_sc.push(blk_k_dev);
                                    a_sc.push(pos_win);
                                    a_sc.push(scores_dev);
                                    a_sc.push(score_stride);
                                    a_sc.push(win_t as u32);
                                    a_sc.push(tpw);
                                    // Suite 19A triage: baseline `ferrite_qsa_score_pages_bf16_wmma`
                                    // beats both `lds_q` (0.58-0.71x) and `m64` (0.65x) on silicon.
                                    emit_one(
                                        target,
                                        launch_stream,
                                        "ferrite_qsa_score_pages_bf16_wmma",
                                        PlanPhase::ExactQsaAttn,
                                        step.layer,
                                        [gx, cliff_pad(qt, gx as u64 * 4), 1],
                                        [128, 1, 1],
                                        0,
                                        a_sc,
                                    )?;
                                }
                                launches += 1;
                                emit_select(target, &mut launches, pos_win, sel_win, nsel_win, win_t)?;
                                t_off += win_t;
                            }
                        }
                    }
                }
            }
            let base_kernel = if ms {
                exact_multiseq_kernel(step.phase, step.kernel).expect("multiseq companion")
            } else {
                manifest_kernel_name(step.kernel)
            };
            // Wave 92 / Wave 97: USEL union-table GQA-8 prefill attention + guarded BQ=2 pair fallback
            // (`T >= 64`, `qsa_score_bucket > 0`, `batch_seqs == 1`), reusing dead `qsa_idx_scores_f32`.
            if base_kernel == "ferrite_attn_qsa_exact_i8"
                && self.w92_qsa_usel
                && self.batch_seqs == 1
                && t_tokens >= 64
                && self.qsa_score_bucket > 0
            {
                let tiles = t_tokens.div_ceil(16);
                let upitch = 8224usize;
                let align64 = |v: usize| (v + 63) & !63;
                let base_off = exact.qsa_idx_scores_f32.byte_offset;
                let ucnt_off = base_off;
                let fb_off = align64(ucnt_off + tiles * 4);
                let prow_off = align64(fb_off + tiles * 4);
                let utab_off = align64(prow_off + t_tokens * 4);
                let usig_off = align64(utab_off + tiles * upitch * 4);
                let total = usig_off + tiles * upitch * 2 - base_off;
                if total <= exact.qsa_idx_scores_f32.byte_len {
                    let arena_base = ctx.arena_base;
                    let p = |s: &VramSlice| arena_base + s.byte_offset as u64;
                    let ucnt = arena_base + ucnt_off as u64;
                    let fb = arena_base + fb_off as u64;
                    let prow = arena_base + prow_off as u64;
                    let utab = arena_base + utab_off as u64;
                    let usig = arena_base + usig_off as u64;

                    let qsa_idx = (step.layer.expect("QSA layer") / 4) as u64;
                    let carved_ns = exact.n_seqs.max(1) as u64;
                    let pages = exact.qsa_pages.max(1) as u64;
                    let heads = self.cfg_snapshot.n_kv_heads as u64;
                    let hd = self.cfg_snapshot.head_dim as u64;
                    let page_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
                    let scale_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
                    let pool = if self.paged_qsa_mode {
                        qsa_idx
                    } else {
                        qsa_idx * carved_ns + self.seq_slot as u64
                    };

                    let q_normed = p(&exact.qsa_q_normed_bf16);
                    let qg_bf16 = p(&exact.qkv_bf16);
                    let k_pages = p(&exact.qsa_k_pages_all) + pool * page_layer;
                    let k_scales = p(&exact.qsa_k_scales_all) + pool * scale_layer;
                    let v_pages = p(&exact.qsa_v_pages_all) + pool * page_layer;
                    let v_scales = p(&exact.qsa_v_scales_all) + pool * scale_layer;
                    let selected_pages = p(&exact.qsa_selected_pages);
                    let num_sel_pages = p(&exact.qsa_num_sel_pages);
                    let positions_dev = p(&exact.qsa_positions);
                    let out_i8 = p(&exact.norm_i8);
                    let out_scales = p(&exact.norm_scales);
                    let pt_dev = p(&exact.qsa_page_table_dev);
                    let pt_stride = pages as u32;

                    let mut a_bld = KernelArgs::new();
                    a_bld.push(selected_pages);
                    a_bld.push(num_sel_pages);
                    a_bld.push(positions_dev);
                    a_bld.push(utab);
                    a_bld.push(usig);
                    a_bld.push(ucnt);
                    a_bld.push(fb);
                    a_bld.push(prow);
                    a_bld.push(t_tokens as u32);
                    a_bld.push(upitch as u32);
                    a_bld.push(6144i32);
                    emit_one(
                        target,
                        launch_stream,
                        "ferrite_w92_usel_build_g16",
                        PlanPhase::ExactQsaAttn,
                        step.layer,
                        [tiles as c_uint, 1, 1],
                        [256, 1, 1],
                        0,
                        a_bld,
                    )?;
                    launches += 1;

                    let mut a_gqa = KernelArgs::new();
                    a_gqa.push(q_normed);
                    a_gqa.push(qg_bf16);
                    a_gqa.push(k_pages);
                    a_gqa.push(k_scales);
                    a_gqa.push(v_pages);
                    a_gqa.push(v_scales);
                    a_gqa.push(utab);
                    a_gqa.push(usig);
                    a_gqa.push(ucnt);
                    a_gqa.push(fb);
                    a_gqa.push(prow);
                    a_gqa.push(out_i8);
                    a_gqa.push(out_scales);
                    a_gqa.push(EXACT_ATTN_SCALE);
                    a_gqa.push(t_tokens as u32);
                    a_gqa.push(upitch as u32);
                    if self.paged_qsa_mode {
                        a_gqa.push(pt_dev);
                        a_gqa.push(ctx.control_dev);
                        a_gqa.push(pt_stride);
                    }
                    emit_one(
                        target,
                        launch_stream,
                        if self.paged_qsa_mode {
                            "ferrite_w97_attn_usel_gqa8_i8_paged"
                        } else {
                            "ferrite_w92_attn_usel_gqa8_i8"
                        },
                        PlanPhase::ExactQsaAttn,
                        step.layer,
                        [2, tiles as c_uint, 1],
                        [256, 1, 1],
                        0,
                        a_gqa,
                    )?;
                    launches += 1;

                    let mut a_fb = KernelArgs::new();
                    a_fb.push(q_normed);
                    a_fb.push(qg_bf16);
                    a_fb.push(k_pages);
                    a_fb.push(k_scales);
                    a_fb.push(v_pages);
                    a_fb.push(v_scales);
                    a_fb.push(selected_pages);
                    a_fb.push(num_sel_pages);
                    a_fb.push(positions_dev);
                    a_fb.push(fb);
                    a_fb.push(out_i8);
                    a_fb.push(out_scales);
                    a_fb.push(EXACT_ATTN_SCALE);
                    a_fb.push(t_tokens as u32);
                    if self.paged_qsa_mode {
                        a_fb.push(pt_dev);
                        a_fb.push(ctx.control_dev);
                        a_fb.push(pt_stride);
                    }
                    emit_one(
                        target,
                        launch_stream,
                        if self.paged_qsa_mode {
                            "ferrite_w97_attn_usel_fallback_pair_i8_paged"
                        } else {
                            "ferrite_w92_attn_usel_fallback_pair_i8"
                        },
                        PlanPhase::ExactQsaAttn,
                        step.layer,
                        [2, (t_tokens as c_uint).div_ceil(2), 1],
                        [32, 1, 1],
                        0,
                        a_fb,
                    )?;
                    launches += 1;
                    continue;
                }
            }
            // Wave 97: paged multi-seq BQ=2 split-KV pair attention (`C = 1..=4`,
            // `tok_per_seq >= 2`, `T <= 32`) + unchanged combine epilogue.
            if self.paged_qsa_mode
                && base_kernel == "ferrite_attn_qsa_exact_i8"
                && self.qsa_pair_splitkv
                && tok_per_seq >= 2
                && t_tokens <= 32
                && exact.qsa_splitkv_scratch.byte_len >= t_tokens * 16 * 258 * 4
            {
                let qsa_idx = (step.layer.expect("QSA layer") / 4) as u64;
                let pages = exact.qsa_pages.max(1) as u64;
                let heads = self.cfg_snapshot.n_kv_heads as u64;
                let hd = self.cfg_snapshot.head_dim as u64;
                let page_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
                let scale_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
                let pool = qsa_idx;
                let arena_base = ctx.arena_base;
                let p = |s: &VramSlice| arena_base + s.byte_offset as u64;
                let skv_base = p(&exact.qsa_splitkv_scratch);
                let max_splits =
                    (exact.qsa_splitkv_scratch.byte_len / (t_tokens * 16 * 258 * 4)).max(1) as u32;
                let desired_splits = if c == 1 {
                    8u32
                } else if t_tokens <= 16 {
                    8
                } else {
                    4
                };
                let n_splits = desired_splits.min(max_splits).max(1);
                let o_bytes = (t_tokens as u64) * 16 * (n_splits as u64) * 256 * 4;
                let ml_bytes = (t_tokens as u64) * 16 * (n_splits as u64) * 4;
                let o_part = skv_base;
                let m_part = skv_base + o_bytes;
                let l_part = m_part + ml_bytes;
                let pt_dev = p(&exact.qsa_page_table_dev);
                let pt_stride = pages as u32;
                let tiles_per_seq = (tok_per_seq as c_uint).div_ceil(8);

                let mut a_skv = KernelArgs::new();
                a_skv.push(p(&exact.qsa_q_normed_bf16));
                a_skv.push(p(&exact.qsa_k_pages_all) + pool * page_layer);
                a_skv.push(p(&exact.qsa_k_scales_all) + pool * scale_layer);
                a_skv.push(p(&exact.qsa_v_pages_all) + pool * page_layer);
                a_skv.push(p(&exact.qsa_v_scales_all) + pool * scale_layer);
                a_skv.push(p(&exact.qsa_selected_pages));
                a_skv.push(p(&exact.qsa_num_sel_pages));
                a_skv.push(p(&exact.qsa_positions));
                a_skv.push(o_part);
                a_skv.push(m_part);
                a_skv.push(l_part);
                a_skv.push(1.0f32 / (hd as f32).sqrt());
                a_skv.push(t_tokens as u32);
                a_skv.push(pt_dev);
                a_skv.push(ctx.control_dev);
                a_skv.push(pt_stride);
                a_skv.push(tok_per_seq as u32);
                emit_one(
                    target,
                    launch_stream,
                    "ferrite_w97_attn_qsa_pair_splitkv_i8_paged",
                    PlanPhase::ExactQsaAttn,
                    step.layer,
                    [2, tiles_per_seq * c as c_uint, n_splits],
                    [128, 1, 1],
                    0,
                    a_skv,
                )?;
                launches += 1;

                let mut a_cmb = KernelArgs::new();
                a_cmb.push(o_part);
                a_cmb.push(m_part);
                a_cmb.push(l_part);
                a_cmb.push(p(&exact.qkv_bf16));
                a_cmb.push(p(&exact.norm_i8));
                a_cmb.push(p(&exact.norm_scales));
                a_cmb.push(n_splits);
                emit_one(
                    target,
                    launch_stream,
                    "ferrite_w83_attn_qsa_pair_splitkv_combine",
                    PlanPhase::ExactQsaAttn,
                    step.layer,
                    [16, t_tokens as c_uint, 1],
                    [64, 1, 1],
                    0,
                    a_cmb,
                )?;
                launches += 1;
                continue;
            }
            // Wave 83: split-KV zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair decode + combine
            // for T = 2..=16 (64 CTAs at T=8, ~16x fewer KV reads than splitkv4).
            if !self.paged_qsa_mode
                && base_kernel == "ferrite_attn_qsa_exact_i8"
                && self.qsa_pair_splitkv
                && self.batch_seqs == 1
                && (2..=16).contains(&t_tokens)
            {
                let qsa_idx = (step.layer.expect("QSA layer") / 4) as u64;
                let carved_ns = exact.n_seqs.max(1) as u64;
                let pages = exact.qsa_pages.max(1) as u64;
                let heads = self.cfg_snapshot.n_kv_heads as u64;
                let hd = self.cfg_snapshot.head_dim as u64;
                let page_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
                let scale_layer = pages * heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
                let pool = qsa_idx * carved_ns + self.seq_slot as u64;
                let arena_base = ctx.arena_base;
                let p = |s: &VramSlice| arena_base + s.byte_offset as u64;
                let skv_base = p(&exact.qsa_splitkv_scratch);
                let o_part = skv_base;
                let m_part = skv_base + 2_097_152;
                let l_part = skv_base + 2_105_344;
                let n_splits = 8u32;

                let mut a_skv = KernelArgs::new();
                a_skv.push(p(&exact.qsa_q_normed_bf16));
                a_skv.push(p(&exact.qsa_k_pages_all) + pool * page_layer);
                a_skv.push(p(&exact.qsa_k_scales_all) + pool * scale_layer);
                a_skv.push(p(&exact.qsa_v_pages_all) + pool * page_layer);
                a_skv.push(p(&exact.qsa_v_scales_all) + pool * scale_layer);
                a_skv.push(p(&exact.qsa_selected_pages));
                a_skv.push(p(&exact.qsa_num_sel_pages));
                a_skv.push(p(&exact.qsa_positions));
                a_skv.push(o_part);
                a_skv.push(m_part);
                a_skv.push(l_part);
                a_skv.push(1.0f32 / (hd as f32).sqrt());
                a_skv.push(t_tokens as u32);
                emit_one(
                    target,
                    launch_stream,
                    "ferrite_w83_attn_qsa_pair_splitkv_i8",
                    PlanPhase::ExactQsaAttn,
                    step.layer,
                    [2, (t_tokens as c_uint).div_ceil(2), n_splits],
                    [32, 1, 1],
                    0,
                    a_skv,
                )?;
                launches += 1;

                let mut a_cmb = KernelArgs::new();
                a_cmb.push(o_part);
                a_cmb.push(m_part);
                a_cmb.push(l_part);
                a_cmb.push(p(&exact.qkv_bf16));
                a_cmb.push(p(&exact.norm_i8));
                a_cmb.push(p(&exact.norm_scales));
                a_cmb.push(n_splits);
                emit_one(
                    target,
                    launch_stream,
                    "ferrite_w83_attn_qsa_pair_splitkv_combine",
                    PlanPhase::ExactQsaAttn,
                    step.layer,
                    [16, t_tokens as c_uint, 1],
                    [64, 1, 1],
                    0,
                    a_cmb,
                )?;
                launches += 1;
                continue;
            }
            let kernel = if base_kernel == "ferrite_attn_qsa_exact_i4r" {
                // Tier 3A: i4r pages keep the serial / split-KV choice
                // (FERRITE_QSA_SPLITKV4=1 selects the 4-wave i4r twin); the
                // pair / wmma / gqa8 probe families are i8-only for now.
                if self.qsa_splitkv4 {
                    "ferrite_w79c_attn_qsa_exact_i4r_splitkv4"
                } else {
                    base_kernel
                }
            } else if base_kernel == "ferrite_attn_qsa_exact_i8" {
                if self.paged_qsa_mode {
                    if c == 1 && self.qsa_pair && t_tokens >= 64 {
                        "ferrite_w97_attn_qsa_pair_i8_lds_paged"
                    } else if c == 1 && self.qsa_wmma && t_tokens >= 24 {
                        "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged"
                    } else if self.qsa_splitkv4 {
                        "ferrite_w97_attn_qsa_splitkv4_i8_paged"
                    } else {
                        "ferrite_w97_attn_qsa_exact_i8_paged"
                    }
                } else if self.qsa_pair && self.batch_seqs == 1 && t_tokens >= 64 {
                    if self.w88_qsa_lds {
                        "ferrite_w88_attn_qsa_pair_i8_lds"
                    } else {
                        "ferrite_w81_attn_qsa_pair_i8"
                    }
                } else if self.qsa_wmma && self.batch_seqs == 1 && t_tokens >= 24 {
                    "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
                } else if self.qsa_gqa8 && self.batch_seqs == 1 && t_tokens >= 64 {
                    "ferrite_w81_attn_qsa_exact_gqa8_i8"
                } else if self.qsa_splitkv4 {
                    "ferrite_w79c_attn_qsa_exact_i8_splitkv4"
                } else {
                    base_kernel
                }
            } else if self.mall_prefetch {
                mall_prefetch_kernel(base_kernel)
            } else {
                base_kernel
            };
            let mut step_eff = step.clone();
            step_eff.kernel = kernel;
            let ctx_seq = ctx;
            let (grid, block, lds) = exact_dispatch_geometry(
                &step_eff,
                t_tokens,
                self.gdn_n_v_heads,
                &off,
                self.batch_seqs,
            );
            let mut args = KernelArgs::new();
            pack_exact_args(
                &mut args,
                &step_eff,
                &ctx_seq,
                exact,
                bindings,
                &off,
                tokens[step.ordinal],
            );
            emit_one(
                target,
                launch_stream,
                kernel,
                step.phase,
                step.layer,
                grid,
                block,
                lds,
                args,
            )?;
            launches += 1;
            if step.phase == PlanPhase::ExactLmHead
                && step.kernel == "ferrite_lm_head_i8p_screen"
            {
                let mut exact_step = step.clone();
                exact_step.kernel = "ferrite_lm_head_i8p_exact";
                let mut args2 = KernelArgs::new();
                pack_exact_args(
                    &mut args2,
                    &exact_step,
                    &ctx_seq,
                    exact,
                    bindings,
                    &off,
                    tokens[step.ordinal],
                );
                emit_one(
                    target,
                    launch_stream,
                    "ferrite_lm_head_i8p_exact",
                    step.phase,
                    step.layer,
                    grid,
                    block,
                    lds,
                    args2,
                )?;
                launches += 1;
            }
            if self.lm_argmax_gpu
                && step.phase == PlanPhase::ExactLmHead
                && !take.is_some_and(|n| n <= 1)
            {
                if self.lm_topk_gpu && t_tokens <= LM_TOPK_MAX_ROWS {
                    let mut args_red = KernelArgs::new();
                    args_red.push(ctx.arena_base + exact.lm_head_logits.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_ids.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_topk_logits.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_topk_ids.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_argmax_logits.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_argmax_ids.byte_offset as u64);
                    args_red.push(self.n_chunks as u32);
                    args_red.push(t_tokens as u32);
                    emit_one(
                        target,
                        launch_stream,
                        "ferrite_w88_lm_head_reduce_topk64",
                        PlanPhase::ExactLmHead,
                        step.layer,
                        [t_tokens as c_uint, 1, 1],
                        [256, 1, 1],
                        0,
                        args_red,
                    )?;
                    launches += 1;
                } else {
                    let mut args_red = KernelArgs::new();
                    args_red.push(ctx.arena_base + exact.lm_head_logits.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_ids.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_argmax_logits.byte_offset as u64);
                    args_red.push(ctx.arena_base + exact.lm_head_argmax_ids.byte_offset as u64);
                    args_red.push(self.n_chunks as u32);
                    args_red.push(t_tokens as u32);
                    emit_one(
                        target,
                        launch_stream,
                        "ferrite_w87_lm_head_reduce_argmax",
                        PlanPhase::ExactLmHead,
                        step.layer,
                        [t_tokens as c_uint, 1, 1],
                        [256, 1, 1],
                        0,
                        args_red,
                    )?;
                    launches += 1;
                }
            }
            if count_spec && spec_ms {
                match step.phase {
                    PlanPhase::ExactGdnConv => spec_inc.0 += 1,
                    PlanPhase::ExactGdnRecurrent => spec_inc.1 += 1,
                    PlanPhase::ExactQsaQkNormRopeKv => spec_inc.2 += 1,
                    PlanPhase::ExactQsaAttn => spec_inc.3 += 1,
                    _ => {}
                }
            }
        }
        if fork_branch != ExactForkBranch::None {
            if let Some(aux) = self.aux_stream.as_ref() {
                if !self.join_events.is_empty() {
                    let join_h = self.join_events[fork_site % self.join_events.len()].handle();
                    self.rt.event_record(join_h, aux.handle())?;
                    self.rt.stream_wait_event(self.stream.handle(), join_h, 0)?;
                }
            }
        }
        Ok((launches, spec_inc))
    }

    /// Wave 92: record all GPU steps of an exact-trunk pass (pre-step PLE snapshot +
    /// optional `hc_enter_broadcast` + stage0 + stage1) for HSA AQL `PassTape` compilation.
    fn record_exact_steps_for_aql(
        &self,
        batch_tokens: usize,
        in_graph_bcast: bool,
        include_tail: bool,
        kv_only_last: bool,
    ) -> Result<Vec<RecordedExactStep>, RuntimeError> {
        let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
        let (stage0, stage1) = self.build_exact_stage_plans(
            batch_tokens,
            self.spec.is_some(),
            self.spec_anchor_mode,
            include_tail,
            kv_only_last,
        );
        let mut recorded = Vec::with_capacity(stage0.steps.len() + stage1.steps.len() + 16);

        if let Some(s) = self.spec {
            if self.spec_anchor_mode
                && !self.paged_qsa_mode
                && !self.skip_pre_step_snapshot(batch_tokens)
            {
                let n_el = ple_exact::PLE_HIST * PLE_HN * exact.n_seqs;
                let mut args = KernelArgs::new();
                args.push(self.arena.slice_device_ptr(&exact.ple_conv_hist_bf16))
                    .push(s.ple_conv_pre)
                    .push(n_el as u32);
                recorded.push(RecordedExactStep {
                    kernel: "ferrite_dflash_copy_bf16",
                    phase: PlanPhase::DflashTapGather,
                    layer: None,
                    grid: [((n_el / 8 + 255) / 256) as c_uint, 1, 1],
                    block: [256, 1, 1],
                    lds: 0,
                    args,
                    barrier: true,
                });
            }
        }
        if in_graph_bcast {
            let hc_stream_dev = self.arena.slice_device_ptr(&exact.hc_stream);
            let hc_x_dev = self.arena.slice_device_ptr(&exact.hc_x_bf16);
            let mut args = KernelArgs::new();
            args.push(hc_x_dev);
            args.push(hc_stream_dev);
            args.push(self.hidden_size as u32);
            args.push(self.hc_count as u32);
            args.push(batch_tokens as u32);
            recorded.push(RecordedExactStep {
                kernel: "ferrite_w86_hc_enter_broadcast_bf16",
                phase: PlanPhase::ExactHcRead,
                layer: Some(0),
                grid: [(self.hidden_size / 256) as c_uint, batch_tokens as c_uint, 1],
                block: [32, 1, 1],
                lds: 0,
                args,
                barrier: true,
            });
        }

        let mut target = ExactEmitTarget::AqlRecord(&mut recorded);
        self.emit_exact_steps(batch_tokens, &stage0, 0, None, false, false, &mut target)
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        self.emit_exact_steps(batch_tokens, &stage1, 0, None, false, false, &mut target)
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        if self.aql_concurrent {
            apply_aql_concurrency(&mut recorded);
        }
        Ok(recorded)
    }

    fn ensure_aql_tape_compiled(
        &mut self,
        key: ExactGraphKey,
        batch_tokens: usize,
        in_graph_bcast: bool,
        include_tail: bool,
        kv_only_last: bool,
    ) -> Result<bool, RuntimeError> {
        if self.aql_init_failed || !is_cacheable_trunk_width(&key) {
            return Ok(false);
        }
        if self.aql_state.is_none() {
            match AqlTrunkState::init() {
                Ok(state) => self.aql_state = Some(state),
                Err(e) => {
                    eprintln!("[ferrite] AQL PassTape init failed ({e}); falling back to HIP graph");
                    self.aql_init_failed = true;
                    return Ok(false);
                }
            }
        }
        if let Some(aql) = self.aql_state.as_mut() {
            if aql.tapes.contains_key(&key) {
                touch_lru_map(&mut aql.tape_lru, &mut aql.lru_tick, &key);
                return Ok(true);
            }
        }
        let mut recorded =
            self.record_exact_steps_for_aql(batch_tokens, in_graph_bcast, include_tail, kv_only_last)?;
        let aql = self.aql_state.as_mut().unwrap();
        let tape = aql.compile_tape(&mut recorded)?;
        let stream = &self.stream;
        insert_lru_cached(
            &mut aql.tapes,
            &mut aql.tape_lru,
            &mut aql.lru_tick,
            aql.max_tapes,
            key,
            tape,
            || {
                // `OwnedAqlTapeDispatcher::submit_pass_tape` waits on `done_signal`,
                // and syncing `stream` ensures no evicted kernarg slab is in flight.
                stream.synchronize()?;
                Ok(())
            },
        )?;
        Ok(true)
    }

    /// Wave 25B — stream sync for the trace's D2H snapshots (the closed
    /// loop's `execute_*` syncs internally at the end of each step).
    pub fn sync_stream(&self) -> Result<(), RuntimeError> {
        if self.restore_pending.load(Ordering::Acquire) {
            if let Some(aux) = self.aux_stream.as_ref() {
                aux.synchronize()?;
            }
            self.restore_pending.store(false, Ordering::Release);
        }
        self.stream
            .synchronize()
            .map_err(|e| RuntimeError::Backend(e.to_string()))
    }

    /// Wave 25B — fill + H2D the QSA position / page planes for ONE leg
    /// (prefill or decode). Extracted verbatim from
    /// `execute_exact_trunk_step_with_embeddings`, which calls this too;
    /// the returned `positions` feed the control block's `seq_pos`.
    pub fn prepare_exact_qsa(
        &mut self,
        batch_t: usize,
        start_pos: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let positions: Vec<u32> = (0..batch_t).map(|t| (start_pos + t) as u32).collect();
        self.qsa_upload_planes(&positions)?;
        Ok(positions)
    }

    /// Wave 29A — lockstep batched decode: ALL `batch_t` rows carry ONE
    /// position (the C sequences decode in lockstep), so every row maps
    /// to the same page/slot and the per-seq QSA launches stay isolated
    /// by their per-seq KV pool slots.
    pub fn prepare_exact_qsa_lockstep(
        &mut self,
        batch_t: usize,
        pos: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let positions = vec![pos as u32; batch_t];
        self.qsa_upload_planes(&positions)?;
        Ok(positions)
    }

    /// Shared QSA plane fill + pinned H2D for a prepared `positions` slice.
    fn qsa_upload_planes(&mut self, positions: &[u32]) -> Result<(), RuntimeError> {
        let (qsa_positions_dev, qsa_s2p_dev, qsa_sel_dev, qsa_nsel_dev, exact_sel_bytes) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.qsa_positions),
                self.arena.slice_device_ptr(&exact.qsa_slot_to_page),
                self.arena.slice_device_ptr(&exact.qsa_selected_pages),
                self.arena.slice_device_ptr(&exact.qsa_num_sel_pages),
                exact.qsa_selected_pages.byte_len,
            )
        };
        let batch_t = positions.len();
        if batch_t > self.max_batch {
            return Err(RuntimeError::BatchTooLarge {
                batch: batch_t,
                max_batch: self.max_batch,
            });
        }
        let n_sel = EXACT_QSA_SELECTED_STRIDE;
        let (pos_off, s2p_off, nsel_off, sel_off, _) = qsa_staging_layout(self.max_batch);
        let max_pos = positions.iter().copied().max().unwrap_or(0);
        // Wave 83 / Wave 97: when the GPU QSA top-512 indexer is active for
        // this step (C=1 legacy, or C=1..=4 in `paged_qsa_mode`),
        // `ferrite_*_qsa_select_*` overwrites both `qsa_selected_pages` and
        // `qsa_num_sel_pages` on GPU before attention runs — skip filling up
        // to 2.0 MiB on CPU and sending it over OCuLink H2D.
        let gpu_selects =
            self.qsa_indexer && (self.paged_qsa_mode || self.batch_seqs == 1) && max_pos >= 2048;
        // Wave 91A: at short context (`max_pos < 2048`, so `n_pages <= 512` for
        // every row), `qsa_selected_pages[t, 0..nsel[t]]` is always `[0..nsel[t]]`,
        // all QSA attention kernels strictly bound reads by `num_sel_pages[t]`,
        // and `select_top512` does not run (`qsa_score_bucket == 0`). Cache the
        // identity rows in `exact.qsa_selected_pages` once and skip both the
        // `t * 512` CPU fill and H2D while `qsa_sel_identity_rows >= batch_t`.
        let short_identity = !gpu_selects && max_pos < 2048;
        let identity_upload_rows =
            if short_identity && batch_t > 0 && self.qsa_sel_identity_rows < batch_t {
                let exact_sel_rows = exact_sel_bytes / (n_sel * std::mem::size_of::<i32>());
                let max_rows = self.max_batch.min(exact_sel_rows);
                let cache_floor = if self.paged_qsa_mode { 32 } else { 16 };
                batch_t.max(cache_floor).min(max_rows)
            } else {
                0
            };
        let upload_sel = !gpu_selects && (!short_identity || identity_upload_rows > 0);
        // Wave 97: in `paged_qsa_mode`, validate and resolve every token's
        // physical write page BEFORE mutating pinned staging or queueing H2D.
        let mut paged_phys_pages: Vec<u32> = Vec::new();
        if self.paged_qsa_mode {
            let c = self.batch_seqs.clamp(1, 4);
            let tok_per_seq = (batch_t / c).max(1);
            paged_phys_pages.reserve(batch_t);
            for (t, &pos) in positions.iter().enumerate() {
                let batch_idx = (t / tok_per_seq).min(c - 1);
                let slot = self.active_slots[batch_idx] as usize;
                let logical_pg = (pos as usize) / EXACT_QSA_PAGE_SLOTS;
                let phys_pg = self
                    .host_page_tables
                    .get(slot)
                    .and_then(|pt| pt.get(logical_pg))
                    .copied()
                    .ok_or_else(|| {
                        RuntimeError::Backend(format!(
                            "paged QSA: logical page {logical_pg} (pos={pos}) out of bounds for slot {slot}"
                        ))
                    })?;
                if phys_pg == u32::MAX {
                    return Err(RuntimeError::Backend(format!(
                        "paged QSA: unmapped logical page {logical_pg} (pos={pos}) for slot {slot}"
                    )));
                }
                paged_phys_pages.push(phys_pg);
            }
        }
        if !short_identity {
            self.qsa_sel_identity_rows = 0;
        }
        let pin_base = self.host_qsa_staging.as_mut_ptr().cast::<u8>();
        unsafe {
            let pos_buf = std::slice::from_raw_parts_mut(pin_base.add(pos_off).cast::<u32>(), batch_t);
            pos_buf.copy_from_slice(positions);
            let s2p_buf = std::slice::from_raw_parts_mut(pin_base.add(s2p_off).cast::<u32>(), batch_t);
            if gpu_selects {
                if self.paged_qsa_mode {
                    s2p_buf.copy_from_slice(&paged_phys_pages);
                } else {
                    for t in 0..batch_t {
                        s2p_buf[t] = positions[t] / EXACT_QSA_PAGE_SLOTS as u32;
                    }
                }
            } else if short_identity {
                let nsel_buf =
                    std::slice::from_raw_parts_mut(pin_base.add(nsel_off).cast::<u32>(), batch_t);
                for t in 0..batch_t {
                    let pos = positions[t];
                    s2p_buf[t] = if self.paged_qsa_mode {
                        paged_phys_pages[t]
                    } else {
                        pos / EXACT_QSA_PAGE_SLOTS as u32
                    };
                    nsel_buf[t] = (pos + 1).div_ceil(EXACT_QSA_PAGE_SLOTS as u32);
                }
                if identity_upload_rows > 0 {
                    let sel_buf = std::slice::from_raw_parts_mut(
                        pin_base.add(sel_off).cast::<i32>(),
                        identity_upload_rows * n_sel,
                    );
                    for (j, slot) in sel_buf[..n_sel].iter_mut().enumerate() {
                        *slot = j as i32;
                    }
                    for r in 1..identity_upload_rows {
                        sel_buf.copy_within(0..n_sel, r * n_sel);
                    }
                }
            } else {
                let nsel_buf =
                    std::slice::from_raw_parts_mut(pin_base.add(nsel_off).cast::<u32>(), batch_t);
                let sel_buf = std::slice::from_raw_parts_mut(
                    pin_base.add(sel_off).cast::<i32>(),
                    batch_t * n_sel,
                );
                sel_buf.fill(0);
                for t in 0..batch_t {
                    let pos = positions[t];
                    // Wave 79A: short context (<= 512 pages) keeps 0..total_pages;
                    // long context (> 512 pages) keeps 16 sink pages (0..16) +
                    // 496 most-recent pages ending at pos / 4.
                    let (page, _) = qsa_page_mapping(pos, n_sel);
                    s2p_buf[t] = if self.paged_qsa_mode {
                        paged_phys_pages[t]
                    } else {
                        page
                    };
                    let row = &mut sel_buf[t * n_sel..(t + 1) * n_sel];
                    nsel_buf[t] = qsa_fill_selected_pages(pos, n_sel, row);
                }
            }
        }
        let stream = self.stream.handle();
        let vec_bytes = batch_t * std::mem::size_of::<u32>();
        unsafe {
            self.rt.memcpy_htod_async(
                qsa_positions_dev as *mut std::ffi::c_void,
                pin_base.add(pos_off).cast::<std::ffi::c_void>(),
                vec_bytes,
                stream,
            )?;
            self.rt.memcpy_htod_async(
                qsa_s2p_dev as *mut std::ffi::c_void,
                pin_base.add(s2p_off).cast::<std::ffi::c_void>(),
                vec_bytes,
                stream,
            )?;
            if !gpu_selects {
                if upload_sel {
                    let sel_rows = if short_identity {
                        identity_upload_rows
                    } else {
                        batch_t
                    };
                    let sel_bytes = sel_rows * n_sel * std::mem::size_of::<i32>();
                    self.rt.memcpy_htod_async(
                        qsa_sel_dev as *mut std::ffi::c_void,
                        pin_base.add(sel_off).cast::<std::ffi::c_void>(),
                        sel_bytes,
                        stream,
                    )?;
                    if short_identity {
                        self.qsa_sel_identity_rows = identity_upload_rows;
                    }
                }
                self.rt.memcpy_htod_async(
                    qsa_nsel_dev as *mut std::ffi::c_void,
                    pin_base.add(nsel_off).cast::<std::ffi::c_void>(),
                    vec_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Wave 25B — fill + push the 64 B control block for one exact leg
    /// (extracted from `execute_exact_trunk_step_with_embeddings`).
    pub fn push_exact_control(
        &mut self,
        step_ctrl: StepControlSlot,
        batch_tokens: usize,
        positions: &[u32],
    ) -> Result<(), RuntimeError> {
        self.control_host = step_ctrl;
        self.control_host.batch_tokens = batch_tokens as u32;
        if self.paged_qsa_mode {
            let c = self.batch_seqs.clamp(1, 4);
            self.control_host.num_seqs_decode = c as u32;
            self.control_host.flags = StepControlSlot::pack_slot_map(&self.active_slots[..c]);
        } else {
            self.control_host.num_seqs_decode = batch_tokens as u32;
        }
        self.control_host.step_index = self.steps as u32;
        let mut positions4 = [0u32; 4];
        for (i, p) in positions.iter().enumerate().take(4) {
            positions4[i] = *p;
        }
        self.control_host.seq_pos = positions4;
        if self.spec.is_some() && self.spec_anchor_mode && self.zero_copy_gdn_restore {
            for (dst, &slot) in self
                .control_host
                .reserved
                .iter_mut()
                .zip(self.gdn_src_slots.iter())
            {
                *dst = if slot >= 0 { (slot + 1) as u32 } else { 0 };
            }
        }
        let control_bytes = std::mem::size_of::<StepControlSlot>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::addr_of!(self.control_host).cast::<u8>(),
                self.control_pin.as_mut_ptr().cast::<u8>(),
                control_bytes,
            );
        }
        self.rt.memcpy_htod_async(
            (self.arena.slice_device_ptr(&self.control_dev)) as *mut std::ffi::c_void,
            self.control_pin.as_ptr(),
            control_bytes,
            self.stream.handle(),
        )?;
        Ok(())
    }

    /// Wave 25B — dispatch one exact-trunk layer range (plus the tail when
    /// `include_tail`). The exact-layer trace runs the partial chain
    /// (0,1) -> (3,4) -> tail on ONE hc_stream with the same packer the
    /// closed loop uses; the PLE seam (layer 1) is skipped on both sides.
    pub fn dispatch_exact_range(
        &mut self,
        t_tokens: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
    ) -> Result<usize, RuntimeError> {
        self.wait_spec_restore()?;
        let hc_pf2 = self.hc_pf2 && self.exact_scratch.as_ref().is_some_and(|e| {
            e.hc_pf2_w_down_bf16.byte_len
                >= EXACT_HC_LOW_RANK * self.hc_count * self.hidden_size * 2
                && e.hc_pf2_part_f32.byte_len >= 4 * t_tokens * (EXACT_HC_LOW_RANK + 4) * 4
        });
        let hc_nonorm = self.hc_nonorm
            && self
                .exact_scratch
                .as_ref()
                .is_some_and(|e| e.hc_norm_scales_f32.byte_len >= t_tokens * self.hc_count * 4);
        let plan = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &self.cfg_snapshot,
            t_tokens,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            self.pk_moe,
            hc_pf2,
            self.moe_w84,
            false,
            hc_nonorm,
            self.lm_head_screened,
            self.w92_plan_options(),
        );
        let launches = self
            .dispatch_exact_steps(t_tokens, &plan, 0, None, true)
            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
        Ok(launches)
    }

    /// Wave 25B — dispatch one exact-trunk layer range (plus the tail when
    /// `include_tail`), dispatching only the steps `[skip, skip + take)`
    /// (all remaining steps when `take` is None). The exact-layer trace
    /// captures MID-LAYER between two partial dispatches of the SAME plan;
    /// the span form keeps the recurrent state from double-applying.
    pub fn dispatch_exact_range_span(
        &mut self,
        t_tokens: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        skip: usize,
        take: Option<usize>,
    ) -> Result<usize, RuntimeError> {
        let hc_pf2 = self.hc_pf2 && self.exact_scratch.as_ref().is_some_and(|e| {
            e.hc_pf2_w_down_bf16.byte_len
                >= EXACT_HC_LOW_RANK * self.hc_count * self.hidden_size * 2
                && e.hc_pf2_part_f32.byte_len >= 4 * t_tokens * (EXACT_HC_LOW_RANK + 4) * 4
        });
        let hc_nonorm = self.hc_nonorm
            && self
                .exact_scratch
                .as_ref()
                .is_some_and(|e| e.hc_norm_scales_f32.byte_len >= t_tokens * self.hc_count * 4);
        let plan = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &self.cfg_snapshot,
            t_tokens,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            self.pk_moe,
            hc_pf2,
            self.moe_w84,
            false,
            hc_nonorm,
            self.lm_head_screened,
            self.w92_plan_options(),
        );
        self.dispatch_exact_plan_span(t_tokens, &plan, skip, take)
    }

    /// Wave 27A — dispatch steps `[skip, skip + take)` of a PRE-BUILT
    /// exact plan without rebuilding the tape per call (the per-phase
    /// profiler times single launches 20x; a plan rebuild would
    /// contaminate every measurement). Host steps are skipped like every
    /// exact dispatch; `skip`/`take` count TAPE STEPS.
    pub fn dispatch_exact_plan_span(
        &mut self,
        t_tokens: usize,
        plan: &DecodeGraphPlan,
        skip: usize,
        take: Option<usize>,
    ) -> Result<usize, RuntimeError> {
        self.wait_spec_restore()?;
        // The production loop in `dispatch_exact_steps` is the single
        // source of truth for exact dispatch semantics; the span form only
        // adds the skip/take window and never counts spec launches.
        self.dispatch_exact_steps(t_tokens, plan, skip, take, false)
            .map_err(|e| RuntimeError::Backend(e.to_string()))
    }

    /// Wave 24B — the closed-loop exact-trunk step: inject the token
    /// embeddings (4 identical HC branches) H2D, refresh + push the
    /// control block, fill the QSA position/page planes, run the Layer-1
    /// PLE seam ([`PleSeam`]: Wave 27A GPU path = CPU gather +
    /// `ple_e_bf16` H2D — since Wave 53A D1 this runs BEFORE the trunk
    /// launch, so the WHOLE trunk (Layer 0 + the five GPU PLE launches +
    /// Layers 1..n + tail) rides ONE hipGraph with zero mid-step host
    /// work; Wave 24B CPU path = D2H hc_stream -> `ple.step` -> bf16 add
    /// -> H2D with the tape's five PLE launches stripped, the seam kept
    /// between the stages), then read back the LM head partials and
    /// reduce them on the host. Zero steady-state allocations. Returns
    /// `(token_id, max_logit)` per sequence.
    fn fill_positions_scratch(
        &mut self,
        batch_tokens: usize,
        start_pos: usize,
        lockstep: bool,
    ) -> Vec<u32> {
        let mut positions = std::mem::take(&mut self.host_positions_scratch);
        positions.clear();
        if lockstep {
            positions.resize(batch_tokens, start_pos as u32);
        } else {
            positions.extend((0..batch_tokens).map(|t| (start_pos + t) as u32));
        }
        positions
    }

    pub fn execute_exact_trunk_step_with_embeddings(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        start_pos: usize,
        ple: Option<PleSeam<'_, '_>>,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        // Wave 29A: batched decode runs C LOCKSTEP sequences at ONE
        // position — every row carries the same `start_pos`.
        let batched = self.batch_seqs > 1;
        let positions = self.fill_positions_scratch(batch_tokens, start_pos, batched);
        let res = self.execute_exact_trunk_step_positions(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            &positions,
            ple,
        );
        self.host_positions_scratch = positions;
        res
    }

    /// Wave 81 — prefill-only exact-trunk chunk that skips the final norm,
    /// LM head (508 MB DRAM pass), and partial-logit D2H readback. Used for
    /// all non-final chunks of a multi-chunk prompt prefill where only the
    /// recurrent / KV / DFlash2 tap states are needed.
    pub fn execute_exact_trunk_prefill_chunk_no_tail(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        start_pos: usize,
        ple: Option<PleSeam<'_, '_>>,
    ) -> Result<(), RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        let positions = self.fill_positions_scratch(batch_tokens, start_pos, false);
        let res = self.execute_exact_trunk_step_positions_inner(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            &positions,
            ple,
            false,
            true,
            kv_only_last_layer_default(),
            None,
        );
        self.host_positions_scratch = positions;
        res.map(|_| ())
    }

    /// Wave 82 — asynchronous non-final prefill chunk (no LM head, no trailing
    /// `stream.synchronize()`). Allows the host to gather the next chunk's PLE
    /// n-gram rows on CPU concurrently while this chunk executes on GPU. The
    /// caller MUST invoke [`finish_async_prefill_chunk`] before starting the
    /// next GPU step, checkpointing, or reading DFlash2 taps.
    pub fn execute_exact_trunk_prefill_chunk_no_tail_async(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        start_pos: usize,
        ple: Option<PleSeam<'_, '_>>,
    ) -> Result<(), RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        let positions = self.fill_positions_scratch(batch_tokens, start_pos, false);
        let res = self.execute_exact_trunk_step_positions_inner(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            &positions,
            ple,
            false,
            false,
            kv_only_last_layer_default(),
            None,
        );
        self.host_positions_scratch = positions;
        res.map(|_| ())
    }

    /// Wave 82 — wait for an in-flight [`execute_exact_trunk_prefill_chunk_no_tail_async`]
    /// chunk to finish on GPU and clear the restore inflight flag.
    pub fn finish_async_prefill_chunk(&mut self) -> Result<(), RuntimeError> {
        self.stream.synchronize()?;
        if let Some(sr) = self.spec_restore.as_mut() {
            sr.inflight = false;
        }
        Ok(())
    }

    /// Wave 83 — final prefill chunk that runs Layers `0..39` across all
    /// `batch_tokens` rows, then runs the final HC write+norm+read + LM head
    /// + 62 KiB partial D2H readback ONLY for the last row (`batch_tokens - 1`),
    /// writing slot 0 of `host_partial_{logits,ids}` (so `lm_head_topk_from_last_step(0, k)`
    /// works directly). Saves 10–64 ms GPU + 15–64 MiB D2H on wide final chunks.
    pub fn execute_exact_trunk_prefill_final_chunk(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        start_pos: usize,
        ple: Option<PleSeam<'_, '_>>,
    ) -> Result<(u32, f32), RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        if batch_tokens <= 1 {
            let out = self.execute_exact_trunk_step_with_embeddings(
                step_ctrl,
                token_embeddings_bf16,
                token_ids,
                start_pos,
                ple,
            )?;
            return out.into_iter().next().ok_or(RuntimeError::NoValidCandidate);
        }
        let positions = self.fill_positions_scratch(batch_tokens, start_pos, false);
        // Run Layers 0..39 asynchronously without the batched T-row tail.
        let res = self.execute_exact_trunk_step_positions_inner(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            &positions,
            ple,
            false,
            false,
            false,
            None,
        );
        self.host_positions_scratch = positions;
        let _ = res?;
        // Now run the 4 single-token (T=1) tail launches on row `last = batch_tokens - 1`,
        // writing row 0 of `hc_norm_bf16` -> `hc_z_f32` -> `norm_i8` -> `lm_head_{logits,ids}`.
        let last = (batch_tokens - 1) as u64;
        let (
            lm_logits_dev,
            lm_ids_dev,
            lm_argmax_logits_dev,
            lm_argmax_ids_dev,
            lm_topk_logits_dev,
            lm_topk_ids_dev,
        ) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            let bindings = self
                .bindings
                .as_ref()
                .ok_or_else(|| RuntimeError::Backend("exact trunk: missing weight bindings".into()))?;
            let p = |s: &VramSlice| self.arena.slice_device_ptr(s);
            let hidden = self.cfg_snapshot.hidden_size as u64;
            let hc = self.cfg_snapshot.hc_count as u64;
            let n_hid = hidden as u32;
            let hn = (hc * hidden) as u32;
            let lr = EXACT_HC_LOW_RANK as u32;
            let sh = self.stream.handle();

            // 1. Layer 39 already folded its MoE + shared-expert output into
            // `hc_stream` via `ExactHcWriteFfn` (since `include_tail == false`
            // emitted `standalone_write`); only grouped RMSNorm of row `last`
            // into row 0 of `hc_norm_bf16` is needed here.
            let f_rms = self
                .kernels
                .kernel("ferrite_hc_grouped_rmsnorm_f32")
                .map_err(|e| RuntimeError::Backend(e.to_string()))?;
            let mut a_rms = KernelArgs::new();
            a_rms.push(p(&exact.hc_stream) + last * hc * hidden * 2);
            a_rms.push(bindings.output_hc_norm);
            a_rms.push(p(&exact.hc_norm_bf16));
            a_rms.push(EXACT_EPS);
            a_rms.push(EXACT_WADD);
            a_rms.push(n_hid);
            a_rms.push(hn);
            launch_kernel(f_rms, [4, 1, 1], [256, 1, 1], 0, sh, &mut a_rms)?;

            // 2. Final HC down projection (row 0 -> row 0 of hc_z_f32).
            let f_dn = self
                .kernels
                .kernel("ferrite_hc_down_inj_fp8")
                .map_err(|e| RuntimeError::Backend(e.to_string()))?;
            let mut a_dn = KernelArgs::new();
            a_dn.push(p(&exact.hc_norm_bf16));
            a_dn.push(bindings.output_hc_down);
            a_dn.push(bindings.scale_addr_or_fallback(bindings.output_hc_down, bindings.output_hc_down));
            a_dn.push(0u64); // w_inj = nullptr
            a_dn.push(p(&exact.hc_z_f32));
            a_dn.push(0u64); // out_inj = nullptr
            a_dn.push(EXACT_INV_HC);
            a_dn.push(hn);
            a_dn.push(lr);
            a_dn.push(hc as u32);
            launch_kernel(
                f_dn,
                [(EXACT_HC_LOW_RANK as c_uint) / 8 + 1, 1, 1],
                [256, 1, 1],
                0,
                sh,
                &mut a_dn,
            )?;

            // 3. Final HC up mix + quant_i8 without FWHT (row 0 -> row 0 of norm_i8/norm_scales).
            let f_up = self
                .kernels
                .kernel("ferrite_hc_up_mix_quant_i8")
                .map_err(|e| RuntimeError::Backend(e.to_string()))?;
            let mut a_up = KernelArgs::new();
            a_up.push(p(&exact.hc_norm_bf16));
            a_up.push(p(&exact.hc_z_f32));
            a_up.push(bindings.output_hc_up);
            a_up.push(bindings.scale_addr_or_fallback(bindings.output_hc_up, bindings.output_hc_up));
            a_up.push(p(&exact.hc_x_bf16));
            a_up.push(p(&exact.norm_i8));
            a_up.push(p(&exact.norm_scales));
            a_up.push(EXACT_NO_FWHT);
            a_up.push(EXACT_INV_HC);
            a_up.push(n_hid);
            a_up.push(hn);
            a_up.push(lr);
            launch_kernel(f_up, [16, 1, 1], [512, 1, 1], 0, sh, &mut a_up)?;

            // 4. Single-token LM head argmax (row 0 -> row 0 of lm_head_logits/lm_head_ids).
            let f_lm = self
                .kernels
                .kernel("ferrite_lm_head_i8_argmax")
                .map_err(|e| RuntimeError::Backend(e.to_string()))?;
            let mut a_lm = KernelArgs::new();
            a_lm.push(p(&exact.norm_i8));
            a_lm.push(p(&exact.norm_scales));
            a_lm.push(bindings.lm_head);
            a_lm.push(bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head));
            a_lm.push(p(&exact.lm_head_logits));
            a_lm.push(p(&exact.lm_head_ids));
            a_lm.push(n_hid);
            a_lm.push(self.cfg_snapshot.vocab_size as u32);
            launch_kernel(f_lm, [LM_HEAD_N_CHUNKS as c_uint, 1, 1], [256, 1, 1], 0, sh, &mut a_lm)?;

            if self.lm_argmax_gpu {
                if self.lm_topk_gpu {
                    let f_red = self
                        .kernels
                        .kernel("ferrite_w88_lm_head_reduce_topk64")
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                    let mut a_red = KernelArgs::new();
                    a_red.push(p(&exact.lm_head_logits));
                    a_red.push(p(&exact.lm_head_ids));
                    a_red.push(p(&exact.lm_head_topk_logits));
                    a_red.push(p(&exact.lm_head_topk_ids));
                    a_red.push(p(&exact.lm_head_argmax_logits));
                    a_red.push(p(&exact.lm_head_argmax_ids));
                    a_red.push(self.n_chunks as u32);
                    a_red.push(1u32);
                    launch_kernel(f_red, [1, 1, 1], [256, 1, 1], 0, sh, &mut a_red)?;
                } else {
                    let f_red = self
                        .kernels
                        .kernel("ferrite_w87_lm_head_reduce_argmax")
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                    let mut a_red = KernelArgs::new();
                    a_red.push(p(&exact.lm_head_logits));
                    a_red.push(p(&exact.lm_head_ids));
                    a_red.push(p(&exact.lm_head_argmax_logits));
                    a_red.push(p(&exact.lm_head_argmax_ids));
                    a_red.push(self.n_chunks as u32);
                    a_red.push(1u32);
                    launch_kernel(f_red, [1, 1, 1], [256, 1, 1], 0, sh, &mut a_red)?;
                }
            }

            (
                p(&exact.lm_head_logits),
                p(&exact.lm_head_ids),
                p(&exact.lm_head_argmax_logits),
                p(&exact.lm_head_argmax_ids),
                p(&exact.lm_head_topk_logits),
                p(&exact.lm_head_topk_ids),
            )
        };

        if self.lm_argmax_gpu {
            if self.lm_topk_gpu {
                let bytes = 64 * std::mem::size_of::<f32>();
                self.rt.memcpy_dtoh_async(
                    self.host_topk_logits.as_mut_ptr().cast::<std::ffi::c_void>(),
                    lm_topk_logits_dev as *const std::ffi::c_void,
                    bytes,
                    self.stream.handle(),
                )?;
                self.rt.memcpy_dtoh_async(
                    self.host_topk_ids.as_mut_ptr().cast::<std::ffi::c_void>(),
                    lm_topk_ids_dev as *const std::ffi::c_void,
                    bytes,
                    self.stream.handle(),
                )?;
                self.stream.synchronize()?;
                if let Some(sr) = self.spec_restore.as_mut() {
                    sr.inflight = false;
                }
                self.host_topk_synced.set(true);
                self.host_partials_synced.set(false);
                self.last_lm_batch_t = 1;
                let logit = unsafe { *self.host_topk_logits.as_ptr().cast::<f32>() };
                let id = unsafe { *self.host_topk_ids.as_ptr().cast::<i32>() };
                if logit.is_nan() || id < 0 || id >= self.vocab_size as i32 {
                    return Err(RuntimeError::NoValidCandidate);
                }
                return Ok((id as u32, logit));
            }
            let bytes = std::mem::size_of::<f32>();
            self.rt.memcpy_dtoh_async(
                self.host_argmax_logits.as_mut_ptr().cast::<std::ffi::c_void>(),
                lm_argmax_logits_dev as *const std::ffi::c_void,
                bytes,
                self.stream.handle(),
            )?;
            self.rt.memcpy_dtoh_async(
                self.host_argmax_ids.as_mut_ptr().cast::<std::ffi::c_void>(),
                lm_argmax_ids_dev as *const std::ffi::c_void,
                bytes,
                self.stream.handle(),
            )?;
            self.stream.synchronize()?;
            if let Some(sr) = self.spec_restore.as_mut() {
                sr.inflight = false;
            }
            self.host_topk_synced.set(false);
            self.host_partials_synced.set(false);
            self.last_lm_batch_t = 1;
            let logit = unsafe { *self.host_argmax_logits.as_ptr().cast::<f32>() };
            let id = unsafe { *self.host_argmax_ids.as_ptr().cast::<i32>() };
            if logit.is_nan() || id < 0 || id >= self.vocab_size as i32 {
                return Err(RuntimeError::NoValidCandidate);
            }
            return Ok((id as u32, logit));
        }

        let bytes = self.n_chunks * std::mem::size_of::<f32>();
        let logits_dst = unsafe { (*self.host_partial_logits.get()).as_mut_ptr() };
        let ids_dst = unsafe { (*self.host_partial_ids.get()).as_mut_ptr() };
        self.rt.memcpy_dtoh_async(
            logits_dst.cast::<std::ffi::c_void>(),
            lm_logits_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.rt.memcpy_dtoh_async(
            ids_dst.cast::<std::ffi::c_void>(),
            lm_ids_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.stream.synchronize()?;
        if let Some(sr) = self.spec_restore.as_mut() {
            sr.inflight = false;
        }
        self.host_topk_synced.set(false);
        self.host_partials_synced.set(true);
        self.last_lm_batch_t = 1;
        let n = self.n_chunks;
        let vocab = self.vocab_size;
        let logits = unsafe {
            std::slice::from_raw_parts((*self.host_partial_logits.get()).as_ptr().cast::<f32>(), n)
        };
        let ids = unsafe {
            std::slice::from_raw_parts((*self.host_partial_ids.get()).as_ptr().cast::<i32>(), n)
        };
        reduce_lm_head_partials(logits, ids, vocab)
    }

    /// Wave 38B — the closed-loop exact-trunk step with EXPLICIT per-row
    /// QSA positions (`positions.len() == token_embeddings_bf16.len()`).
    /// The multi-seq speculative verify needs row-major positions
    /// (`positions[s * DF_BLOCK + t] = pos[s] + t`) so each sequence's
    /// 8-token chain rides its OWN causal window in its OWN KV pool slot.
    pub fn execute_exact_trunk_step_positions(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        positions: &[u32],
        ple: Option<PleSeam<'_, '_>>,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        self.execute_exact_trunk_step_positions_with_tap_hook(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            positions,
            ple,
            None,
        )
    }

    /// Wave 92 — exact-trunk step with an optional callback fired once the
    /// Layer-36 DFlash2 tap gather completes on `self.stream` (when
    /// `spec_ingest_overlap` is enabled, splits the trunk into two pure
    /// single-stream graphs and invokes `on_taps_ready(aux_stream, tap_ready_event)`
    /// between them so drafter `ingest` overlaps Layers 36..39 + LM head).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_exact_trunk_step_positions_with_tap_hook(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        positions: &[u32],
        ple: Option<PleSeam<'_, '_>>,
        on_taps_ready: Option<
            &mut dyn FnMut(*mut std::ffi::c_void, *mut std::ffi::c_void) -> Result<(), RuntimeError>,
        >,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        self.execute_exact_trunk_step_positions_inner(
            step_ctrl,
            token_embeddings_bf16,
            token_ids,
            positions,
            ple,
            true,
            true,
            false,
            on_taps_ready,
        )
    }

    /// Wave 80 / 89 / 97: bucketed QSA score width (0 when `max_pos < 2048` or
    /// indexer off; else `ceil(max_complete / 4096) * 4096`).
    fn compute_qsa_score_bucket(&self, max_pos: u32) -> u32 {
        if self.qsa_indexer && (self.paged_qsa_mode || self.batch_seqs == 1) && max_pos >= 2048 {
            let max_complete = (max_pos + 1) / 4;
            let step = 4096;
            max_complete.div_ceil(step) * step
        } else {
            0
        }
    }

    fn build_exact_stage_plans(
        &self,
        batch_tokens: usize,
        spec_on: bool,
        spec_anchor: bool,
        include_tail: bool,
        kv_only_last: bool,
    ) -> (DecodeGraphPlan, DecodeGraphPlan) {
        let pk_moe = self.pk_moe;
        let hc_pf2 = self.hc_pf2
            && self.exact_scratch.as_ref().is_some_and(|e| {
                e.hc_pf2_w_down_bf16.byte_len
                    >= EXACT_HC_LOW_RANK * self.hc_count * self.hidden_size * 2
                    && e.hc_pf2_part_f32.byte_len >= 4 * batch_tokens * (EXACT_HC_LOW_RANK + 4) * 4
            });
        let moe_w84 = self.moe_w84;
        let hc_nonorm = self.hc_nonorm
            && self
                .exact_scratch
                .as_ref()
                .is_some_and(|e| e.hc_norm_scales_f32.byte_len >= batch_tokens * self.hc_count * 4);
        let lm_head_screened = self.lm_head_screened;
        let w92_opts = self.w92_plan_options();
        let s0 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &self.cfg_snapshot,
            batch_tokens,
            0,
            1,
            false,
            spec_on,
            spec_on && spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            false,
            hc_nonorm,
            lm_head_screened,
            w92_opts,
        );
        let s1 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &self.cfg_snapshot,
            batch_tokens,
            1,
            self.cfg_snapshot.n_layers,
            include_tail,
            spec_on,
            spec_on && spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            if spec_on && spec_anchor {
                false
            } else {
                kv_only_last
            },
            hc_nonorm,
            lm_head_screened,
            w92_opts,
        );
        (s0, s1)
    }

    /// Wave 89: Pre-capture & instantiate exact spec-verify HIP graphs (and restore
    /// graphs) for the requested `(batch_tokens, pos_for_bucket)` pairs at startup
    /// so `FERRITE_ADAPTIVE_DRAFT=1` pays 0 ms mid-decode capture penalty.
    pub fn prewarm_spec_verify_graphs(
        &mut self,
        widths: &[usize],
        positions_for_buckets: &[usize],
    ) -> Result<usize, RuntimeError> {
        if self.spec.is_none() || (!self.exact_hip_graph && !self.aql_tape_enabled) {
            return Ok(0);
        }
        let anchor_prev = self.spec_anchor_mode;
        let bucket_prev = self.qsa_score_bucket;
        let identity_prev = self.qsa_sel_identity_rows;
        let res = self.prewarm_spec_verify_graphs_inner(widths, positions_for_buckets);
        self.spec_anchor_mode = anchor_prev;
        self.qsa_score_bucket = bucket_prev;
        self.qsa_sel_identity_rows = identity_prev;
        res
    }

    /// Wave 97 / v0.2 — prewarm spec-verify AQL `PassTape` / HIP graphs for each
    /// active batch size `c` in `active_c_values` (1..=min(n_seqs, 4)) and each
    /// per-sequence verify block width `w` in `widths` (`total_t = c * w`).
    /// Temporarily uploads identity page-table entries (`0..max_page`) for
    /// dummy `active_slots = [0..c]`, captures/compiles the slot-invariant
    /// tapes/graphs (`key_seq_slot = 0`), and restores all slot/page-table
    /// state cleanly before returning.
    pub fn prewarm_spec_verify_graphs_paged(
        &mut self,
        active_c_values: &[usize],
        widths: &[usize],
        bucket_positions: &[usize],
    ) -> Result<usize, RuntimeError> {
        if !self.paged_qsa_mode {
            return Err(RuntimeError::Backend(
                "prewarm_spec_verify_graphs_paged requires new_with_bindings_exact_paged".to_owned(),
            ));
        }
        if self.spec.is_none() || (!self.exact_hip_graph && !self.aql_tape_enabled) {
            return Ok(0);
        }
        let (carved_ns, pool_pages) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (exact.n_seqs.max(1), exact.qsa_pool_pages)
        };
        let prev_batch_seqs = self.batch_seqs;
        let prev_seq_slot = self.seq_slot;
        let prev_active_slots = self.active_slots;
        let prev_anchor = self.spec_anchor_mode;
        let prev_bucket = self.qsa_score_bucket;
        let prev_identity = self.qsa_sel_identity_rows;

        let max_c = active_c_values
            .iter()
            .copied()
            .filter(|&c| c >= 1 && c <= carved_ns.min(4))
            .max()
            .unwrap_or(0);
        let max_pos = bucket_positions.iter().copied().max().unwrap_or(0);
        let max_init_pages = ((max_pos / EXACT_QSA_PAGE_SLOTS) + 2).min(pool_pages);
        let saved_pt_prefixes: Vec<Vec<u32>> = (0..max_c)
            .map(|s| self.host_page_tables[s][..max_init_pages].to_vec())
            .collect();
        let identity_pt: Vec<u32> = (0..max_init_pages).map(|i| i as u32).collect();

        let res = (|| -> Result<usize, RuntimeError> {
            for s in 0..max_c {
                if !identity_pt.is_empty() {
                    self.upload_page_table_slot(s, &identity_pt)?;
                }
            }
            let mut total_captured = 0usize;
            for &c in active_c_values {
                if c == 0 || c > carved_ns.min(4) {
                    continue;
                }
                let dummy_slots: Vec<u32> = (0..c as u32).collect();
                self.set_active_slots(&dummy_slots)?;
                let total_widths: Vec<usize> = widths
                    .iter()
                    .copied()
                    .filter_map(|w| w.checked_mul(c))
                    .filter(|&t| t > 0 && t <= self.max_batch)
                    .collect();
                if !total_widths.is_empty() {
                    total_captured +=
                        self.prewarm_spec_verify_graphs_inner(&total_widths, bucket_positions)?;
                }
            }
            Ok(total_captured)
        })();

        for (s, saved) in saved_pt_prefixes.iter().enumerate() {
            if !saved.is_empty() {
                let _ = self.upload_page_table_slot(s, saved);
            }
        }
        let _ = self.stream.synchronize();
        self.batch_seqs = prev_batch_seqs;
        self.seq_slot = prev_seq_slot;
        self.active_slots = prev_active_slots;
        self.spec_anchor_mode = prev_anchor;
        self.qsa_score_bucket = prev_bucket;
        self.qsa_sel_identity_rows = prev_identity;
        self.prestaged_qsa_ctrl = None;
        self.prestaged_ctrl_snapshot = None;
        res
    }

    fn prewarm_spec_verify_graphs_inner(
        &mut self,
        widths: &[usize],
        positions_for_buckets: &[usize],
    ) -> Result<usize, RuntimeError> {
        self.spec_anchor_mode = true;
        let can_gpu_bcast =
            self.hidden_size > 0 && self.hidden_size % 256 == 0 && self.has_hc_enter_bcast;
        let split_avail = self.spec_ingest_overlap
            && self.batch_seqs == 1
            && !self.aql_tape_enabled
            && self.aux_stream.is_some()
            && self.tap_ready_event.is_some()
            && self.ingest_done_event.is_some();
        let mut captured = 0usize;
        for &w in widths {
            if w == 0 || w > self.max_batch || (w >= 256 && !self.wide_hip_graph) {
                continue;
            }
            let in_graph_bcast = w >= 4 && can_gpu_bcast;
            for &base_pos in positions_for_buckets {
                let qsa_score_bucket = self.compute_qsa_score_bucket(base_pos as u32);
                self.qsa_score_bucket = qsa_score_bucket;
                let key_slot = exact_graph_key_seq_slot(
                    self.paged_qsa_mode,
                    true,
                    self.active_slots[0],
                    self.seq_slot,
                );
                let key: ExactGraphKey = (
                    w,
                    self.batch_seqs,
                    key_slot,
                    true,
                    true,
                    qsa_score_bucket,
                    true,
                    false,
                    self.lm_topk_gpu,
                    self.lm_head_screened,
                );
                if !is_cacheable_trunk_width(&key) {
                    continue;
                }
                if self.aql_tape_enabled && !self.aql_init_failed && (1..=128).contains(&w) {
                    if let Some(aql) = self.aql_state.as_mut() {
                        if aql.tapes.contains_key(&key) {
                            touch_lru_map(&mut aql.tape_lru, &mut aql.lru_tick, &key);
                            continue;
                        }
                    }
                    if self.ensure_aql_tape_compiled(key, w, in_graph_bcast, true, false)? {
                        self.mark_exact_graph_seen(key, 2);
                        captured += 1;
                        continue;
                    }
                }
                if !self.exact_hip_graph {
                    continue;
                }
                if split_avail {
                    if self.exact_split_graphs.contains_key(&key) {
                        touch_lru_map(
                            &mut self.exact_split_graph_lru,
                            &mut self.graph_lru_tick,
                            &key,
                        );
                        continue;
                    }
                    let (stage0, stage1) = self.build_exact_stage_plans(w, true, true, true, false);
                    if let Some(idx) = stage1
                        .steps
                        .iter()
                        .position(|s| s.phase == PlanPhase::DflashTapGather && s.layer == Some(36))
                    {
                        let pre_count = idx + 1;
                        self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                        self.snapshot_spec_state(w)?;
                        if in_graph_bcast {
                            self.dispatch_hc_enter_broadcast_bf16(w)?;
                        }
                        self.dispatch_exact_steps_with_fork(w, &stage0, 0, None, false, false)
                            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        self.dispatch_exact_steps_with_fork(
                            w,
                            &stage1,
                            0,
                            Some(pre_count),
                            false,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let g_pre = self.stream.end_capture()?.instantiate()?;

                        self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                        self.dispatch_exact_steps_with_fork(
                            w,
                            &stage1,
                            pre_count,
                            None,
                            false,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let g_post = self.stream.end_capture()?.instantiate()?;

                        let stream = &self.stream;
                        insert_lru_cached(
                            &mut self.exact_split_graphs,
                            &mut self.exact_split_graph_lru,
                            &mut self.graph_lru_tick,
                            self.max_exact_split_graphs,
                            key,
                            (g_pre, g_post),
                            || {
                                stream.synchronize()?;
                                Ok(())
                            },
                        )?;
                        self.mark_exact_graph_seen(key, 2);
                        captured += 1;
                        continue;
                    }
                }
                if self.exact_graphs.contains_key(&key) {
                    touch_lru_map(&mut self.exact_graph_lru, &mut self.graph_lru_tick, &key);
                    continue;
                }
                let (stage0, stage1) = self.build_exact_stage_plans(w, true, true, true, false);
                self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                self.snapshot_spec_state(w)?;
                if in_graph_bcast {
                    self.dispatch_hc_enter_broadcast_bf16(w)?;
                }
                self.dispatch_exact_steps(w, &stage0, 0, None, false)
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                self.dispatch_exact_steps(w, &stage1, 0, None, false)
                    .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                let graph = self.stream.end_capture()?;
                let exec = graph.instantiate()?;
                let stream = &self.stream;
                insert_lru_cached(
                    &mut self.exact_graphs,
                    &mut self.exact_graph_lru,
                    &mut self.graph_lru_tick,
                    self.max_exact_graphs,
                    key,
                    exec,
                    || {
                        stream.synchronize()?;
                        Ok(())
                    },
                )?;
                self.mark_exact_graph_seen(key, 2);
                captured += 1;
            }
            if !self.paged_qsa_mode
                && w >= 2
                && self.spec_restore_graph
                && self.spec_restore.is_some()
            {
                let c = self.batch_seqs.min(4).max(1);
                let use_aux = (self.restore_overlap || self.async_gdn_commit)
                    && self.aux_stream.is_some()
                    && self.fork_event.is_some()
                    && self.restore_done_event.is_some();
                let bufs: &[bool] = if self.async_gdn_commit {
                    &[false, true]
                } else {
                    &[false]
                };
                for &buf in bufs {
                    let rkey = (c as u64, w as u64, buf as u64);
                    if !self
                        .spec_restore
                        .as_ref()
                        .unwrap()
                        .graphs
                        .contains_key(&rkey)
                    {
                        self.capture_spec_restore_graph(c, w, buf, use_aux)?;
                        self.spec_restore.as_mut().unwrap().seen.insert(rkey, 2);
                    }
                }
            }
        }
        Ok(captured)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_exact_trunk_step_positions_inner(
        &mut self,
        step_ctrl: StepControlSlot,
        token_embeddings_bf16: &[&[u16]],
        token_ids: &[i64],
        positions: &[u32],
        ple: Option<PleSeam<'_, '_>>,
        include_tail: bool,
        sync_after: bool,
        kv_only_last_layer: bool,
        mut on_taps_ready: Option<
            &mut dyn FnMut(*mut std::ffi::c_void, *mut std::ffi::c_void) -> Result<(), RuntimeError>,
        >,
    ) -> Result<Vec<(u32, f32)>, RuntimeError> {
        let batch_tokens = token_embeddings_bf16.len();
        if batch_tokens == 0 || batch_tokens > self.max_batch {
            return Err(RuntimeError::BatchTooLarge { batch: batch_tokens, max_batch: self.max_batch });
        }
        // Device pointers first (u64 copies): the &mut self legs below
        // (inject / dispatch / sync) must not conflict with a layout
        // borrow.
        let (
            hc_stream_dev,
            lm_logits_dev,
            lm_ids_dev,
            lm_argmax_logits_dev,
            lm_argmax_ids_dev,
            lm_topk_logits_dev,
            lm_topk_ids_dev,
        ) = {
            let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
            (
                self.arena.slice_device_ptr(&exact.hc_stream),
                self.arena.slice_device_ptr(&exact.lm_head_logits),
                self.arena.slice_device_ptr(&exact.lm_head_ids),
                self.arena.slice_device_ptr(&exact.lm_head_argmax_logits),
                self.arena.slice_device_ptr(&exact.lm_head_argmax_ids),
                self.arena.slice_device_ptr(&exact.lm_head_topk_logits),
                self.arena.slice_device_ptr(&exact.lm_head_topk_ids),
            )
        };
        if !self.ple_prefaulted {
            if let Some(ple) = ple.as_ref() {
                match ple {
                    PleSeam::Gpu(gatherer, ple_state) => {
                        gatherer.prefetch_tokens(ple_state, token_ids)
                    }
                    PleSeam::GpuBatched(gatherer, states) => {
                        for (s, st) in states.iter().enumerate() {
                            gatherer.prefetch_tokens(st, &token_ids[s..s + 1]);
                        }
                    }
                    PleSeam::GpuSpecBatched(gatherer, states, block) => {
                        for (s, st) in states.iter().enumerate() {
                            gatherer.prefetch_tokens(st, &token_ids[s * block..(s + 1) * block]);
                        }
                    }
                    PleSeam::Cpu(..)
                    | PleSeam::GpuPreGathered(..)
                    | PleSeam::GpuHostPinned => {}
                }
            }
        }
        let kv_only_last = kv_only_last_layer && !include_tail && !self.spec_anchor_mode;
        let batched = self.batch_seqs > 1;
        if positions.len() != batch_tokens {
            return Err(RuntimeError::Backend(format!(
                "{batch_tokens} rows vs {} QSA positions",
                positions.len()
            )));
        }
        let current_snapshot = (
            self.batch_seqs,
            self.active_slots,
            self.gdn_src_slots,
            self.spec.is_some(),
            self.spec_anchor_mode,
            self.zero_copy_gdn_restore,
            self.steps,
        );
        let prestaged_hit = matches!(
            (self.prestaged_qsa_ctrl.take(), self.prestaged_ctrl_snapshot.take()),
            (Some((p_pos, p_ctrl, true)), Some(snap))
                if p_pos.as_slice() == positions
                    && p_ctrl == step_ctrl
                    && snap == current_snapshot
        );
        if !prestaged_hit {
            self.qsa_upload_planes(positions)?;
        }
        let cpu_seam = matches!(&ple, Some(PleSeam::Cpu(..)));
        let in_graph_bcast =
            self.inject_token_embeddings_hc_enter_h2d_mode(token_embeddings_bf16, !cpu_seam)?;
        if !prestaged_hit {
            let ctrl_batch = if self.paged_qsa_mode {
                let c = self.batch_seqs.clamp(1, 4);
                (batch_tokens / c).max(1)
            } else if self.spec.is_some() && self.spec_anchor_mode {
                DF_BLOCK.min(batch_tokens)
            } else if batched {
                1
            } else {
                batch_tokens
            };
            let ctrl_pos_n = if batched && self.spec.is_none() && !self.paged_qsa_mode {
                1
            } else {
                4
            };
            self.push_exact_control(
                step_ctrl,
                ctrl_batch,
                &positions[..positions.len().min(ctrl_pos_n)],
            )?;
        }
        self.wait_spec_restore()?;
        let max_pos = positions.iter().copied().max().unwrap_or(0);
        let qsa_score_bucket = self.compute_qsa_score_bucket(max_pos);
        self.qsa_score_bucket = qsa_score_bucket;
        let key_slot = exact_graph_key_seq_slot(
            self.paged_qsa_mode,
            self.spec_anchor_mode,
            self.active_slots[0],
            self.seq_slot,
        );
        let key: ExactGraphKey = (
            batch_tokens,
            self.batch_seqs,
            key_slot,
            self.spec.is_some(),
            self.spec_anchor_mode,
            qsa_score_bucket,
            include_tail,
            kv_only_last,
            self.lm_topk_gpu,
            self.lm_head_screened,
        );
        let mut ple = ple;
        if !cpu_seam {
            self.ple_seam_work(ple.take(), batch_tokens, token_ids, hc_stream_dev)?;
        }

        let use_split_ingest = self.spec_ingest_overlap
            && self.spec.is_some()
            && self.spec_anchor_mode
            && include_tail
            && !cpu_seam
            && self.batch_seqs == 1
            && !self.aql_tape_enabled
            && on_taps_ready.is_some()
            && self.aux_stream.is_some()
            && self.tap_ready_event.is_some()
            && self.ingest_done_event.is_some();
        let cacheable_width = is_cacheable_trunk_width(&key);
        let use_aql = self.aql_tape_enabled
            && !self.aql_init_failed
            && !cpu_seam
            && cacheable_width
            && (1..=128).contains(&batch_tokens);
        let hip_graph_eligible = self.exact_hip_graph
            && !cpu_seam
            && cacheable_width
            && (batch_tokens < 256 || self.wide_hip_graph);

        // 1-lookup steady-state fast paths (bypass exact_graph_seen lookup/update).
        let mut dispatched = false;
        if use_aql {
            if let Some(aql) = self.aql_state.as_mut() {
                if aql.tapes.contains_key(&key) {
                    touch_lru_map(&mut aql.tape_lru, &mut aql.lru_tick, &key);
                    let tape = aql.tapes.get(&key).unwrap();
                    self.stream.synchronize()?;
                    if let Some(sr) = self.spec_restore.as_mut() {
                        sr.inflight = false;
                    }
                    if let Err(e) = aql.dispatcher.submit_pass_tape(tape, aql_submit_timeout_ns()) {
                        aql.dispatcher.mark_faulted();
                        aql.faulted.store(true, Ordering::Release);
                        return Err(RuntimeError::Hal(e));
                    }
                    self.exact_aql_tape_replays += 1;
                    dispatched = true;
                }
            }
        } else if use_split_ingest && hip_graph_eligible {
            if self.exact_split_graphs.contains_key(&key) {
                touch_lru_map(
                    &mut self.exact_split_graph_lru,
                    &mut self.graph_lru_tick,
                    &key,
                );
                let (g_pre, g_post) = self.exact_split_graphs.get(&key).unwrap();
                g_pre.launch(&self.stream)?;
                let tap_ready_h = self.tap_ready_event.as_ref().unwrap().handle();
                let aux_h = self.aux_stream.as_ref().unwrap().handle();
                self.rt.event_record(tap_ready_h, self.stream.handle())?;
                if let Some(hook) = on_taps_ready.take() {
                    hook(aux_h, tap_ready_h)?;
                }
                g_post.launch(&self.stream)?;
                self.exact_hip_graph_replays += 1;
                dispatched = true;
            }
        } else if hip_graph_eligible {
            if self.exact_graphs.contains_key(&key) {
                touch_lru_map(&mut self.exact_graph_lru, &mut self.graph_lru_tick, &key);
                let exec = self.exact_graphs.get(&key).unwrap();
                exec.launch(&self.stream)?;
                self.exact_hip_graph_replays += 1;
                dispatched = true;
            }
        }

        if !dispatched {
            let seen = if cacheable_width {
                self.bump_exact_graph_seen(key)
            } else {
                0
            };
            let mut handled = false;
            if use_aql && seen >= 2
                && self.ensure_aql_tape_compiled(
                    key,
                    batch_tokens,
                    in_graph_bcast,
                    include_tail,
                    kv_only_last,
                )?
            {
                self.stream.synchronize()?;
                if let Some(sr) = self.spec_restore.as_mut() {
                    sr.inflight = false;
                }
                let aql = self.aql_state.as_mut().unwrap();
                let tape = aql.tapes.get(&key).unwrap();
                if let Err(e) = aql.dispatcher.submit_pass_tape(tape, aql_submit_timeout_ns()) {
                    aql.dispatcher.mark_faulted();
                    aql.faulted.store(true, Ordering::Release);
                    return Err(RuntimeError::Hal(e));
                }
                self.exact_aql_tape_replays += 1;
                handled = true;
            }
            if !handled && use_split_ingest {
                let (stage0, stage1) = self.build_exact_stage_plans(
                    batch_tokens,
                    self.spec.is_some(),
                    self.spec_anchor_mode,
                    include_tail,
                    kv_only_last,
                );
                let split_idx = stage1
                    .steps
                    .iter()
                    .position(|s| s.phase == PlanPhase::DflashTapGather && s.layer == Some(36));
                if let Some(idx) = split_idx {
                    let pre_count = idx + 1;
                    if hip_graph_eligible && seen >= 2 {
                        self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                        self.snapshot_spec_state(batch_tokens)?;
                        if in_graph_bcast {
                            self.dispatch_hc_enter_broadcast_bf16(batch_tokens)?;
                        }
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage0,
                            0,
                            None,
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage1,
                            0,
                            Some(pre_count),
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let g_pre = self.stream.end_capture()?.instantiate()?;

                        self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage1,
                            pre_count,
                            None,
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let g_post = self.stream.end_capture()?.instantiate()?;

                        g_pre.launch(&self.stream)?;
                        let tap_ready_h = self.tap_ready_event.as_ref().unwrap().handle();
                        let aux_h = self.aux_stream.as_ref().unwrap().handle();
                        self.rt.event_record(tap_ready_h, self.stream.handle())?;
                        if let Some(hook) = on_taps_ready.take() {
                            hook(aux_h, tap_ready_h)?;
                        }
                        g_post.launch(&self.stream)?;
                        let stream = &self.stream;
                        insert_lru_cached(
                            &mut self.exact_split_graphs,
                            &mut self.exact_split_graph_lru,
                            &mut self.graph_lru_tick,
                            self.max_exact_split_graphs,
                            key,
                            (g_pre, g_post),
                            || {
                                stream.synchronize()?;
                                Ok(())
                            },
                        )?;
                        self.exact_hip_graph_replays += 1;
                    } else {
                        self.snapshot_spec_state(batch_tokens)?;
                        if in_graph_bcast {
                            self.dispatch_hc_enter_broadcast_bf16(batch_tokens)?;
                        }
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage0,
                            0,
                            None,
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage1,
                            0,
                            Some(pre_count),
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let tap_ready_h = self.tap_ready_event.as_ref().unwrap().handle();
                        let aux_h = self.aux_stream.as_ref().unwrap().handle();
                        self.rt.event_record(tap_ready_h, self.stream.handle())?;
                        if let Some(hook) = on_taps_ready.take() {
                            hook(aux_h, tap_ready_h)?;
                        }
                        self.dispatch_exact_steps_with_fork(
                            batch_tokens,
                            &stage1,
                            pre_count,
                            None,
                            true,
                            false,
                        )
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                    }
                    handled = true;
                }
            }
            if !handled {
                if hip_graph_eligible && seen >= 2 {
                    if !self.exact_graphs.contains_key(&key) {
                        let (stage0, stage1) = self.build_exact_stage_plans(
                            batch_tokens,
                            self.spec.is_some(),
                            self.spec_anchor_mode,
                            include_tail,
                            kv_only_last,
                        );
                        self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                        self.snapshot_spec_state(batch_tokens)?;
                        if in_graph_bcast {
                            self.dispatch_hc_enter_broadcast_bf16(batch_tokens)?;
                        }
                        self.dispatch_exact_steps(batch_tokens, &stage0, 0, None, true)
                            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        self.dispatch_exact_steps(batch_tokens, &stage1, 0, None, true)
                            .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                        let graph = self.stream.end_capture()?;
                        let exec = graph.instantiate()?;
                        let stream = &self.stream;
                        insert_lru_cached(
                            &mut self.exact_graphs,
                            &mut self.exact_graph_lru,
                            &mut self.graph_lru_tick,
                            self.max_exact_graphs,
                            key,
                            exec,
                            || {
                                stream.synchronize()?;
                                Ok(())
                            },
                        )?;
                    }
                    if let Some(exec) = self.exact_graphs.get(&key) {
                        exec.launch(&self.stream)?;
                    }
                    self.exact_hip_graph_replays += 1;
                } else {
                    let (stage0, stage1) = self.build_exact_stage_plans(
                        batch_tokens,
                        self.spec.is_some(),
                        self.spec_anchor_mode,
                        include_tail,
                        kv_only_last,
                    );
                    let stage1 = if cpu_seam {
                        DecodeGraphPlan {
                            steps: stage1
                                .steps
                                .into_iter()
                                .filter(|s| !is_ple_gpu_phase(s.phase))
                                .collect(),
                            counts: stage1.counts,
                        }
                    } else {
                        stage1
                    };
                    self.snapshot_spec_state(batch_tokens)?;
                    if in_graph_bcast {
                        self.dispatch_hc_enter_broadcast_bf16(batch_tokens)?;
                    }
                    let stage0_launches = self
                        .dispatch_exact_steps(batch_tokens, &stage0, 0, None, true)
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                    if cpu_seam {
                        self.ple_seam_work(ple, batch_tokens, token_ids, hc_stream_dev)?;
                    }
                    let stage1_launches = self
                        .dispatch_exact_steps(batch_tokens, &stage1, 0, None, true)
                        .map_err(|e| RuntimeError::Backend(e.to_string()))?;
                    let _ = stage0_launches + stage1_launches;
                }
            }
        }
        if let Some(hook) = on_taps_ready.take() {
            if let (Some(aux), Some(tap_ev)) =
                (self.aux_stream.as_ref(), self.tap_ready_event.as_ref())
            {
                self.rt.event_record(tap_ev.handle(), self.stream.handle())?;
                hook(aux.handle(), tap_ev.handle())?;
            }
        }
        // --- 6. Exact LM head partial readback + stream sync. ---
        self.steps += 1;
        if !include_tail {
            if sync_after {
                self.stream.synchronize()?;
                if let Some(sr) = self.spec_restore.as_mut() {
                    sr.inflight = false;
                }
            }
            return Ok(Vec::new());
        }
        if self.lm_argmax_gpu {
            if self.lm_topk_gpu && batch_tokens <= LM_TOPK_MAX_ROWS {
                let bytes = batch_tokens * 64 * std::mem::size_of::<f32>();
                self.rt.memcpy_dtoh_async(
                    self.host_topk_logits.as_mut_ptr().cast::<std::ffi::c_void>(),
                    lm_topk_logits_dev as *const std::ffi::c_void,
                    bytes,
                    self.stream.handle(),
                )?;
                self.rt.memcpy_dtoh_async(
                    self.host_topk_ids.as_mut_ptr().cast::<std::ffi::c_void>(),
                    lm_topk_ids_dev as *const std::ffi::c_void,
                    bytes,
                    self.stream.handle(),
                )?;
                self.stream.synchronize()?;
                if let Some(sr) = self.spec_restore.as_mut() {
                    sr.inflight = false;
                }
                self.host_topk_synced.set(true);
                self.host_partials_synced.set(false);
                self.last_lm_batch_t = batch_tokens;
                let vocab = self.vocab_size as i32;
                let logits = unsafe {
                    std::slice::from_raw_parts(
                        self.host_topk_logits.as_ptr().cast::<f32>(),
                        batch_tokens * 64,
                    )
                };
                let ids = unsafe {
                    std::slice::from_raw_parts(
                        self.host_topk_ids.as_ptr().cast::<i32>(),
                        batch_tokens * 64,
                    )
                };
                return (0..batch_tokens)
                    .map(|i| {
                        let logit = logits[i * 64];
                        let id = ids[i * 64];
                        if logit.is_nan() || id < 0 || id >= vocab {
                            Err(RuntimeError::NoValidCandidate)
                        } else {
                            Ok((id as u32, logit))
                        }
                    })
                    .collect();
            }
            let bytes = batch_tokens * std::mem::size_of::<f32>();
            self.rt.memcpy_dtoh_async(
                self.host_argmax_logits.as_mut_ptr().cast::<std::ffi::c_void>(),
                lm_argmax_logits_dev as *const std::ffi::c_void,
                bytes,
                self.stream.handle(),
            )?;
            self.rt.memcpy_dtoh_async(
                self.host_argmax_ids.as_mut_ptr().cast::<std::ffi::c_void>(),
                lm_argmax_ids_dev as *const std::ffi::c_void,
                bytes,
                self.stream.handle(),
            )?;
            self.stream.synchronize()?;
            if let Some(sr) = self.spec_restore.as_mut() {
                sr.inflight = false;
            }
            self.host_topk_synced.set(false);
            self.host_partials_synced.set(false);
            self.last_lm_batch_t = batch_tokens;
            let vocab = self.vocab_size as i32;
            let logits = unsafe {
                std::slice::from_raw_parts(
                    self.host_argmax_logits.as_ptr().cast::<f32>(),
                    batch_tokens,
                )
            };
            let ids = unsafe {
                std::slice::from_raw_parts(
                    self.host_argmax_ids.as_ptr().cast::<i32>(),
                    batch_tokens,
                )
            };
            return (0..batch_tokens)
                .map(|i| {
                    let logit = logits[i];
                    let id = ids[i];
                    if logit.is_nan() || id < 0 || id >= vocab {
                        Err(RuntimeError::NoValidCandidate)
                    } else {
                        Ok((id as u32, logit))
                    }
                })
                .collect();
        }
        let bytes = batch_tokens * self.n_chunks * std::mem::size_of::<f32>();
        let logits_dst = unsafe { (*self.host_partial_logits.get()).as_mut_ptr() };
        let ids_dst = unsafe { (*self.host_partial_ids.get()).as_mut_ptr() };
        self.rt.memcpy_dtoh_async(
            logits_dst.cast::<std::ffi::c_void>(),
            lm_logits_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.rt.memcpy_dtoh_async(
            ids_dst.cast::<std::ffi::c_void>(),
            lm_ids_dev as *const std::ffi::c_void,
            bytes,
            self.stream.handle(),
        )?;
        self.stream.synchronize()?;
        if let Some(sr) = self.spec_restore.as_mut() {
            sr.inflight = false;
        }
        self.host_topk_synced.set(false);
        self.host_partials_synced.set(true);
        self.last_lm_batch_t = batch_tokens;
        let n = self.n_chunks;
        let vocab = self.vocab_size;
        let logits = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_logits.get()).as_ptr().cast::<f32>(),
                batch_tokens * n,
            )
        };
        let ids = unsafe {
            std::slice::from_raw_parts(
                (*self.host_partial_ids.get()).as_ptr().cast::<i32>(),
                batch_tokens * n,
            )
        };
        (0..batch_tokens)
            .map(|i| {
                reduce_lm_head_partials(
                    &logits[i * n..(i + 1) * n],
                    &ids[i * n..(i + 1) * n],
                    vocab,
                )
            })
            .collect()
    }

    /// Wave 32B — the Layer-1 PLE seam's HOST half. Wave 53A D1: the GPU
    /// seam's gather + H2D queue BEFORE the trunk launch (ONE whole-trunk
    /// hipGraph replay follows with zero mid-step host work); the CPU
    /// seam keeps its between-stage position (its `PleExact::step` reads
    /// the post-Layer-0 stream). GPU seams: CPU n-gram hash + gather
    /// (< 20 us/tok, zero projection dequant) into the pre-allocated
    /// staging buffer + ONE tiny `ple_e_bf16` H2D on the SAME stream
    /// (zero D2H sync bubble). CPU seam: the Wave 24B reference
    /// D2H -> `PleExact::step` -> bf16 add -> H2D path with its internal
    /// stream sync. The device conv history rolls inside
    /// `ferrite_ple_conv_inject_bf16`; only `PleState.ids` (the committed-id
    /// window the gatherer hashes) stays on host.
    fn ple_seam_work(
        &mut self,
        ple: Option<PleSeam<'_, '_>>,
        batch_tokens: usize,
        token_ids: &[i64],
        hc_stream_dev: u64,
    ) -> Result<(), RuntimeError> {
        match ple {
            Some(PleSeam::GpuBatched(gatherer, states)) => {
                // Wave 29A: one committed-id window per lockstep sequence.
                // The gather runs on the host WHILE the GPU executes the
                // Stage-0 graph, then ONE C * 4 KiB H2D queues ahead of
                // the Stage-1 PLE launches on the same stream.
                if states.len() != batch_tokens {
                    return Err(RuntimeError::Backend(format!(
                        "batched PLE seam: {} states for {batch_tokens} sequences",
                        states.len()
                    )));
                }
                let emb = ple_exact::PLE_EMBED_DIM;
                let words = batch_tokens * emb;
                let ple_buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_ple_e.as_mut_ptr().cast::<u16>(),
                        words,
                    )
                };
                for (s, st) in states.iter_mut().enumerate() {
                    gatherer.gather_tokens_bf16_serial(
                        st,
                        &token_ids[s..s + 1],
                        &mut ple_buf[s * emb..(s + 1) * emb],
                    );
                }
                let ple_e_dev = {
                    let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
                    self.arena.slice_device_ptr(&exact.ple_e_bf16)
                };
                self.rt.memcpy_htod_async(
                    ple_e_dev as *mut std::ffi::c_void,
                    self.host_ple_e.as_ptr(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            Some(PleSeam::GpuSpecBatched(gatherer, states, block)) => {
                // Wave 38B: multi-seq speculative verify — each state
                // gathers its sequence's `block` rows and advances its
                // window by the whole block (the chain contract per seq).
                if states.len() * block != batch_tokens {
                    return Err(RuntimeError::Backend(format!(
                        "spec-batched PLE seam: {} states x {block} rows for {batch_tokens} rows",
                        states.len()
                    )));
                }
                let emb = ple_exact::PLE_EMBED_DIM;
                let words = batch_tokens * emb;
                let ple_buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_ple_e.as_mut_ptr().cast::<u16>(),
                        words,
                    )
                };
                for (s, st) in states.iter_mut().enumerate() {
                    // Wave 81: when `ple_ngram` is NOT prefaulted (`FERRITE_NO_PREFAULT=1`),
                    // parallelize cold-page faults across up to 8 threads on T>=4 spec
                    // verify blocks so decode never stalls on QD=1 serial NVMe reads.
                    if !self.ple_prefaulted && block >= 4 {
                        gatherer.gather_tokens_bf16_bounded(
                            st,
                            &token_ids[s * block..(s + 1) * block],
                            &mut ple_buf[s * block * emb..(s + 1) * block * emb],
                            8,
                        );
                    } else {
                        gatherer.gather_tokens_bf16_serial(
                            st,
                            &token_ids[s * block..(s + 1) * block],
                            &mut ple_buf[s * block * emb..(s + 1) * block * emb],
                        );
                    }
                }
                let ple_e_dev = {
                    let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
                    self.arena.slice_device_ptr(&exact.ple_e_bf16)
                };
                self.rt.memcpy_htod_async(
                    ple_e_dev as *mut std::ffi::c_void,
                    self.host_ple_e.as_ptr(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            Some(PleSeam::Gpu(gatherer, ple_state)) => {
                // Wave 79B: the cap was the Wave 26A "PLE conv window"
                // guard (PLE_HIST + 1 = 10 rows). Every GPU PLE kernel is
                // T-generic — `ferrite_ple_conv_inject_bf16` rolls its 9-slot
                // history through an in-thread token loop (bit-exact vs
                // repeated short calls), the gate/quant grids are per
                // token, and the projections are batched companions — and
                // BOTH staging buffers are carved at `max_batch`
                // (`host_ple_e` and the `ple_e_bf16` device plane), so the
                // cap rides the backend's row capacity. The serve prefill
                // runs T = SERVE_MAX_T = 32 through this seam.
                if batch_tokens > self.max_batch {
                    return Err(RuntimeError::BatchTooLarge {
                        batch: batch_tokens,
                        max_batch: self.max_batch,
                    });
                }
                let words = batch_tokens * ple_exact::PLE_EMBED_DIM;
                let ple_buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_ple_e.as_mut_ptr().cast::<u16>(),
                        words,
                    )
                };
                // Wave 32A: speculative verify advances the window by ALL
                // T block tokens here; the gather is a pure function of the
                // id window, and the caller OVERWRITES `ids` with the last
                // two committed tokens right after the rollback.
                // Wave 81: when `ple_ngram` is NOT prefaulted (`FERRITE_NO_PREFAULT=1`)
                // and the chunk is wide (`T >= 8`), gather across up to 16 worker
                // threads to saturate NVMe queue depth instead of QD=1 serial faults.
                if !self.ple_prefaulted && batch_tokens >= 8 {
                    gatherer.gather_tokens_bf16_bounded(ple_state, token_ids, ple_buf, 16);
                } else {
                    gatherer.gather_tokens_bf16_serial(ple_state, token_ids, ple_buf);
                }
                let ple_e_dev = {
                    let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
                    self.arena.slice_device_ptr(&exact.ple_e_bf16)
                };
                self.rt.memcpy_htod_async(
                    ple_e_dev as *mut std::ffi::c_void,
                    self.host_ple_e.as_ptr(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            Some(PleSeam::GpuPreGathered(rows)) => {
                if batch_tokens > self.max_batch {
                    return Err(RuntimeError::BatchTooLarge {
                        batch: batch_tokens,
                        max_batch: self.max_batch,
                    });
                }
                let words = batch_tokens * ple_exact::PLE_EMBED_DIM;
                if rows.len() != words {
                    return Err(RuntimeError::Backend(format!(
                        "pre-gathered PLE seam: {} words vs expected {words}",
                        rows.len()
                    )));
                }
                let ple_buf = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_ple_e.as_mut_ptr().cast::<u16>(),
                        words,
                    )
                };
                ple_buf.copy_from_slice(rows);
                let ple_e_dev = {
                    let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
                    self.arena.slice_device_ptr(&exact.ple_e_bf16)
                };
                self.rt.memcpy_htod_async(
                    ple_e_dev as *mut std::ffi::c_void,
                    self.host_ple_e.as_ptr(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            Some(PleSeam::GpuHostPinned) => {
                if batch_tokens > self.max_batch {
                    return Err(RuntimeError::BatchTooLarge {
                        batch: batch_tokens,
                        max_batch: self.max_batch,
                    });
                }
                let words = batch_tokens * ple_exact::PLE_EMBED_DIM;
                let ple_e_dev = {
                    let exact = self.exact_scratch.as_ref().ok_or(RuntimeError::NoScratch)?;
                    self.arena.slice_device_ptr(&exact.ple_e_bf16)
                };
                self.rt.memcpy_htod_async(
                    ple_e_dev as *mut std::ffi::c_void,
                    self.host_ple_e.as_ptr(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            Some(PleSeam::Cpu(ple_engine, ple_state)) => {
                if batch_tokens > ple_exact::PLE_HIST + 1 {
                    return Err(RuntimeError::BatchTooLarge {
                        batch: batch_tokens,
                        max_batch: ple_exact::PLE_HIST + 1,
                    });
                }
                self.stream.synchronize()?;
                let row_words = self.hc_count * self.hidden_size;
                let words = batch_tokens * row_words;
                // D2H straight into the pre-allocated seam buffer (no
                // per-step alloc): the bf16 words decode into host_hc_out,
                // then host_hc_q's memory becomes the injection buffer.
                self.rt.memcpy_dtoh_async(
                    self.host_hc_q.as_mut_ptr().cast::<std::ffi::c_void>(),
                    hc_stream_dev as *const std::ffi::c_void,
                    words * 2,
                    self.stream.handle(),
                )?;
                self.stream.synchronize()?;
                let q_raw = unsafe {
                    std::slice::from_raw_parts(self.host_hc_q.as_ptr() as *const u16, words)
                };
                for i in 0..words {
                    self.host_hc_out[i] = decode_bf16_to_f32(q_raw[i]);
                }
                let inj = unsafe {
                    std::slice::from_raw_parts_mut(self.host_hc_q.as_mut_ptr(), words)
                };
                ple_engine.step(ple_state, token_ids, &self.host_hc_out[..words], inj);
                // bf16(res) + f32(inj), rounded back to bf16 at the seam.
                for i in 0..words {
                    let combined = ple_exact::bf16_round(self.host_hc_out[i]) + inj[i];
                    self.host_hc_out[i] = ple_exact::bf16_round(combined);
                }
                let out_words = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_hc_q.as_mut_ptr().cast::<u16>(),
                        words,
                    )
                };
                for (dst, &v) in out_words.iter_mut().zip(self.host_hc_out[..words].iter()) {
                    *dst = f32_to_bf16_bits(v);
                }
                self.rt.memcpy_htod_async(
                    hc_stream_dev as *mut std::ffi::c_void,
                    out_words.as_ptr().cast::<std::ffi::c_void>(),
                    words * 2,
                    self.stream.handle(),
                )?;
            }
            None => {}
        }
        Ok(())
    }

    /// Fill the 64 B control block from the batch and window (the full
    /// per-step setter for the live loop). `seq_pos` carries up to 4
    /// sequence positions; longer batches clamp (the slot is 64 B by
    /// contract).
    pub fn prepare_control(&mut self, batch: &StepBatch, step_index: u32, draft_window: u32) {
        self.refresh_control(batch);
        self.control_host.step_index = step_index;
        self.control_host.draft_window = draft_window;
    }

    /// Refresh the batch-derived control fields for one step. The
    /// kernel/caller-owned fields (`draft_window`, `accepted_tokens`,
    /// `gdn_ping_pong`, `qsa_exact_bound`) survive: the card's
    /// `ferrite_step_advance_v1` updates acceptance and parity in place.
    fn refresh_control(&mut self, batch: &StepBatch) {
        self.control_host.step_index = self.steps as u32;
        self.control_host.batch_tokens = batch.t_tokens as u32;
        self.control_host.num_seqs_decode = batch.decode.len() as u32;
        let mut positions = [0u32; 4];
        for (i, row) in batch.decode.iter().enumerate().take(4) {
            positions[i] = row.seq;
        }
        self.control_host.seq_pos = positions;
    }

    /// Dispatch every GPU `KernelStep` of `plan` into the live stream
    /// (Wave 15 Slice A: the exact loop `execute_step` used to inline, so
    /// the same code feeds the direct-launch path AND the graph-capture
    /// path — inside `begin_capture`/`end_capture` these launches are
    /// recorded into the graph instead of executing). Host-RAM steps and
    /// the PLE inject H2D step stay host-side. The per-`batch_t` AQL tape
    /// is recorded here on step 1 (one packet per GPU dispatch);
    /// steady-state steps re-track the exact packet count.
    fn dispatch_gpu_steps(
        &mut self,
        batch: &StepBatch,
        plan: &DecodeGraphPlan,
    ) -> Result<(), EngineError> {
        let tape = self
            .tapes
            .entry(batch.t_tokens)
            .or_insert_with(|| AqlTape::with_capacity(plan.counts.total_launches));
        let record_tape = tape.is_empty();
        if !record_tape {
            // Steady state (Wave 8 Slice B): the tape was recorded on step
            // 1 — re-track its exact packet count for the AQL ring replay
            // hook instead of re-recording.
            self.tape_packet_count = tape.len();
        }
        for step in &plan.steps {
            match step.phase {
                PlanPhase::PlePrefetch | PlanPhase::DflashContext | PlanPhase::DflashQuery => {
                    // Host-RAM steps: no device dispatch (the PLE prefetch
                    // warms host n-gram rows; the DFlash2 context/query
                    // passes run on the host side of the verify block).
                }
                PlanPhase::PleInjectH2d => {
                    // The injection vector already crossed H2D above (the
                    // plan places the inject on layer 1, behind layer 0).
                }
                _ => {
                    let func = self.kernels.kernel(manifest_kernel_name(step.kernel))?;
                    let (grid, block, lds) = dispatch_geometry(step, batch.t_tokens, self.gdn_n_v_heads);
                    // Wave 5 Slice B: per-step argument packing. With
                    // scratch + bindings present, each phase packs its real
                    // device pointers; otherwise the Slice-A placeholder
                    // quad is packed for every step.
                    let mut args = KernelArgs::new();
                    pack_phase_args(
                        &mut args,
                        step,
                        batch.t_tokens,
                        self.arena.slice_device_ptr(&self.control_dev),
                        self.arena.slice_device_ptr(&self.ple_dev),
                        self.arena.base_ptr(),
                        self.steps,
                        self.scratch.as_ref(),
                        self.bindings.as_ref(),
                    );
                    launch_kernel(func, grid, block, lds, self.stream.handle(), &mut args)?;
                    if record_tape {
                        tape.push(HsaKernelDispatchPacket::new_zero_spill(
                            func.handle() as u64,
                            0, // kernarg staging lands with the live queue consumer
                            grid,
                            [block[0] as u16, block[1] as u16, block[2] as u16],
                            lds as u32,
                            false,
                            ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
                            ferrite_hal::aql::HSA_FENCE_SCOPE_AGENT,
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

impl ExecutionBackend for Gfx1201LiveBackend {
    /// Execute one decode step:
    /// 1. update the 64 B control block and push it H2D (async);
    /// 2. copy the PLE injection vector H2D into its frozen slice;
    /// 3. dispatch every planned `KernelStep` — GPU kernels through
    ///    [`launch_kernel`] with `KernelArgs` (`kernelParams[i] = &arg`),
    ///    host steps recorded, the PLE inject step as its H2D copy. With
    ///    `hip_graph_enabled`, step 3 instead captures the whole GPU chain
    ///    into one HIP Graph on the first step per batch width and replays
    ///    the cached graph with ONE `hipGraphLaunch` afterwards (Wave 15
    ///    Slice A; the control/PLE H2D copies above stay outside the graph);
    /// 4. synchronize via [`device_sync_or_fault_stop`] (fail-stop: a
    ///    failed sync marks every RAII guard faulted);
    /// 5. read the sampled token IDs back D2H and return one per row,
    ///    decode rows first then prefill rows (the [`ExecutionBackend`]
    ///    contract).
    fn execute_step(
        &mut self,
        batch: &StepBatch,
        plan: &DecodeGraphPlan,
        ple_vec: &[f32],
    ) -> Result<Vec<u32>, EngineError> {
        // --- 0. Wave 18: zero the MoE down accumulator before the tape
        // dispatch so every layer's `ferrite_moe_w4nl_down_i8` atomicAdd starts
        // at a clean 0.0f. The zeros buffer is a startup pre-allocation:
        // 0 steady-state heap allocations.
        if let Some(scratch) = self.scratch.as_ref() {
            let zeros_bytes =
                batch.t_tokens.max(1) * MOE_DOWN_HIDDEN as usize * std::mem::size_of::<f32>();
            let zeros_dst =
                (self.arena.slice_device_ptr(&scratch.moe_accum_f32)) as *mut std::ffi::c_void;
            self.rt.memcpy_htod_async(
                zeros_dst,
                self.host_moe_accum_zeros.as_ptr().cast::<std::ffi::c_void>(),
                zeros_bytes.min(self.host_moe_accum_zeros.len()),
                self.stream.handle(),
            )?;
        }

        // --- 1. Control block: refresh batch-derived fields + one async H2D. ---
        self.refresh_control(batch);
        let control_bytes = std::mem::size_of::<StepControlSlot>();
        let control_src = std::ptr::addr_of!(self.control_host).cast::<std::ffi::c_void>();
        let control_dst = (self.arena.slice_device_ptr(&self.control_dev)) as *mut std::ffi::c_void;
        self.rt
            .memcpy_htod_async(control_dst, control_src, control_bytes, self.stream.handle())?;

        // --- 2. PLE injection vector H2D (<= 320 words, ADR 0002). ---
        let ple_words = ple_vec.len().min(PLE_INJECT_WORDS);
        if ple_words > 0 {
            let ple_src = ple_vec.as_ptr().cast::<std::ffi::c_void>();
            let ple_dst =
                (self.arena.slice_device_ptr(&self.ple_dev)) as *mut std::ffi::c_void;
            self.rt.memcpy_htod_async(
                ple_dst,
                ple_src,
                ple_words * std::mem::size_of::<f32>(),
                self.stream.handle(),
            )?;
        }

        // --- 3. Dispatch the compiled tape. ---
        // Wave 15 Slice A: HIP Graph capture/replay. The control block and
        // the PLE injection vector already crossed H2D above — OUTSIDE the
        // graph — so a replay reads the updated VRAM control/PLE values
        // without recapturing. `dispatch_gpu_steps` owns the per-`batch_t`
        // AQL tape record in both paths.
        if self.hip_graph_enabled {
            if let Some(exec) = self.hip_graphs.get(&batch.t_tokens) {
                // Steady state: ONE hipGraphLaunch replays the whole
                // captured 208-kernel decode chain.
                exec.launch(&self.stream)?;
                self.hip_graph_replays += 1;
            } else {
                // First step for this batch width: capture the entire GPU
                // chain into a graph, instantiate it, cache it, then run
                // it once through the graph (no second direct pass).
                self.stream.begin_capture(HipStreamCaptureMode::ThreadLocal)?;
                self.dispatch_gpu_steps(batch, plan)?;
                let graph = self.stream.end_capture()?;
                let exec = graph.instantiate()?;
                exec.launch(&self.stream)?;
                self.hip_graphs.insert(batch.t_tokens, exec);
            }
        } else {
            self.dispatch_gpu_steps(batch, plan)?;
        }

        // --- 4. Fail-stop synchronize. ---
        let mut arena_guard = ArenaFailStop(&mut self.arena);
        let mut guards: Vec<&mut dyn FailStop> =
            Vec::with_capacity(6 + self.kernels.modules().len() + self.hip_graphs.len());
        guards.push(&mut self.stream);
        if let Some(aux) = self.aux_stream.as_mut() {
            guards.push(aux);
        }
        if let Some(ev) = self.fork_event.as_mut() {
            guards.push(ev);
        }
        if let Some(ev) = self.join_event.as_mut() {
            guards.push(ev);
        }
        for ev in self.fork_events.iter_mut() {
            guards.push(ev);
        }
        for ev in self.join_events.iter_mut() {
            guards.push(ev);
        }
        if let Some(ev) = self.restore_done_event.as_mut() {
            guards.push(ev);
        }
        if let Some(ev) = self.tap_ready_event.as_mut() {
            guards.push(ev);
        }
        if let Some(ev) = self.ingest_done_event.as_mut() {
            guards.push(ev);
        }
        guards.push(&mut arena_guard);
        for module in self.kernels.modules_mut() {
            guards.push(module);
        }
        // Wave 15 Slice A: every cached graph executable joins the
        // fail-stop set (a device fault skips hipGraphExecDestroy too).
        for (_, exec) in self.hip_graphs.iter_mut() {
            guards.push(exec);
        }
        device_sync_or_fault_stop(&self.rt, &mut guards)?;

        // --- 5. Sampled token readback (D2H), one token per row. ---
        let n_rows = batch.n_seqs().min(SAMPLED_TOKEN_CAPACITY);
        let samples_dst = self.samples_host.as_mut_ptr().cast::<std::ffi::c_void>();
        let samples_src =
            (self.arena.slice_device_ptr(&self.samples_dev)) as *mut std::ffi::c_void;
        self.rt.memcpy_dtoh_async(
            samples_dst,
            samples_src,
            n_rows * std::mem::size_of::<u32>(),
            self.stream.handle(),
        )?;
        self.stream.synchronize()?;
        self.steps += 1;
        Ok(self.samples_host[..n_rows].to_vec())
    }
}

// ---------------------------------------------------------------------------
// CPU-only tests: fake libamdhip64 shim, no GPU, no real ROCm.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::Mutex;

    /// Serializes the fake-.so build/load (the file lives in the shared
    /// process temp dir, like the ferrite-hal fakes).
    static FAKE_LIVE_LOCK: Mutex<()> = Mutex::new(());

    /// Offset of `gcnArchName` inside the mirrored props struct (the fake
    /// shim writes the arch name there).
    const GCN_OFF: usize = std::mem::offset_of!(ferrite_hal::hip_ffi::HipDeviceProps, gcn_arch_name);

    /// A fresh fake runtime per test: the `.so` C counters are shared
    /// (reset via `fake_reset`), but each load gets its own
    /// [`AllocationCounters`], so one test's frozen steady state never
    /// leaks into another's backend build.
    /// Caller must hold `FAKE_LIVE_LOCK`.
    fn fake_live() -> Arc<HipRuntime> {
        let dir = std::env::temp_dir();
        let src_path = dir.join("ferrite_gfx1201_backend_fake.c");
        let so_path = dir.join("ferrite_gfx1201_backend_fake.so");
        std::fs::write(&src_path, fake_source()).unwrap();
        let ok = Command::new("cc")
            .args(["-shared", "-fPIC", "-x", "c"])
            .arg(&src_path)
            .arg("-o")
            .arg(&so_path)
            .status()
            .expect("cc must exist for the fake-live tests");
        assert!(ok.success(), "cc failed to build the fake live shim");
        let owned = so_path.to_str().unwrap().to_owned();
        let path: &'static str = Box::leak(owned.into_boxed_str());
        Arc::new(HipRuntime::load_from(&[path]).expect("fake live shim must load"))
    }

    fn fake_source() -> String {
        format!(
            r#"
#include <string.h>
long f_malloc_calls, f_free_calls, f_stream_create_calls, f_stream_destroy_calls;
long f_module_load_calls, f_module_unload_calls, f_launch_calls, f_device_sync_calls;
long f_htod_calls, f_dtoh_calls, f_last_htod_bytes, f_last_dtoh_bytes;
long f_begin_capture_calls, f_end_capture_calls, f_instantiate_calls;
long f_graph_launch_calls, f_graph_destroy_calls, f_graph_exec_destroy_calls;
long f_host_alloc_calls, f_host_free_calls;
long f_event_create_calls, f_event_destroy_calls, f_event_record_calls, f_stream_wait_event_calls;
long f_stream_sync_calls, f_aux_launch_calls, f_aux_graph_launch_calls, f_aux_stream_sync_calls;
void* f_tracked_aux_stream;
long f_set_device;
int f_device_sync_fail;
#define GCN_OFF {GCN_OFF}
static void put(char* base, const char* s) {{
    char* d = base + GCN_OFF; int i = 0;
    while (s[i]) {{ d[i] = s[i]; i++; }}
    d[i] = 0;
}}
int hipGetDeviceCount(int* n) {{ *n = 1; return 0; }}
int hipGetDevicePropertiesR0600(void* p, int idx) {{
    (void)idx; put(p, "gfx1201:sramecc+:xnack-"); return 0;
}}
int hipSetDevice(int d) {{ f_set_device = d; return 0; }}
/* 1 GiB static block: the fake arena device memory (Wave 9 Slice C
   memcpys really copy, so H2D seeds are visible to D2H readback). The
   Wave 32B exact-trunk test carves ~70 MiB of ExactScratchLayout; the
   Wave 33A 4-slot seq_slot test carves the per-seq state planes FOUR
   times (~290 MiB: 30-layer GDN state 60 MiB + conv rings + QSA KV
   pools + PLE histories per sequence), so the block must outgrow the
   old 256 MiB (demand-zero pages: only the touched offsets commit). */
static char blk[1024*1024*1024];
static char sblk[32*1024*1024];
int hipMalloc(void** p, size_t n) {{
    f_malloc_calls++; *p = (n <= sizeof(sblk)) ? sblk : blk; return 0;
}}
int hipFree(void* p) {{ f_free_calls++; return 0; }}
int hipMemcpyHtoDAsync(void* d, const void* s, size_t n, void* st) {{
    (void)st; f_htod_calls++; f_last_htod_bytes = (long)n; memcpy(d, s, n); return 0;
}}
int hipMemcpyDtoHAsync(void* d, const void* s, size_t n, void* st) {{
    (void)st; f_dtoh_calls++; f_last_dtoh_bytes = (long)n; memcpy(d, s, n); return 0;
}}
int hipMemcpyDtoDAsync(void* d, const void* s, size_t n, void* st) {{
    (void)st; memcpy(d, s, n); return 0;
}}
static char f_stream_slots[64][64];
static unsigned f_stream_slot_idx = 0;
int hipStreamCreate(void** s) {{
    f_stream_create_calls++;
    *s = f_stream_slots[(f_stream_slot_idx++) & 63u];
    return 0;
}}
int hipStreamDestroy(void* s) {{ (void)s; f_stream_destroy_calls++; return 0; }}
int hipStreamSynchronize(void* s) {{
    f_stream_sync_calls++;
    if (f_tracked_aux_stream && s == f_tracked_aux_stream) f_aux_stream_sync_calls++;
    return 0;
}}
int hipDeviceSynchronize(void) {{ f_device_sync_calls++; return f_device_sync_fail; }}
int hipModuleLoad(void** m, const char* f) {{ f_module_load_calls++; static char m2[64]; *m = m2; return 0; }}
int hipModuleUnload(void* m) {{ f_module_unload_calls++; return 0; }}
int hipModuleGetFunction(void** f, void* m, const char* n) {{ static char fn[64]; (void)m; (void)n; *f = fn; return 0; }}
int hipModuleLaunchKernel(void* f, unsigned a, unsigned b, unsigned c,
                          unsigned d, unsigned e, unsigned g,
                          size_t lds, void* st, void** kp, void** ex) {{
    (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g;
    (void)lds; (void)kp; (void)ex;
    f_launch_calls++;
    if (f_tracked_aux_stream && st == f_tracked_aux_stream) f_aux_launch_calls++;
    return 0;
}}
int hipStreamBeginCapture(void* st, int mode) {{
    (void)st; (void)mode; f_begin_capture_calls++; return 0;
}}
int hipStreamEndCapture(void* st, void** g) {{
    (void)st; f_end_capture_calls++; static char gr[64]; *g = gr; return 0;
}}
int hipGraphInstantiate(void** ge, void* g, void* en, char* lb, size_t bs) {{
    (void)g; (void)en; (void)lb; (void)bs; f_instantiate_calls++; static char ge2[64]; *ge = ge2; return 0;
}}
int hipGraphLaunch(void* ge, void* st) {{
    (void)ge; f_graph_launch_calls++;
    if (f_tracked_aux_stream && st == f_tracked_aux_stream) f_aux_graph_launch_calls++;
    return 0;
}}
int hipGraphDestroy(void* g) {{ (void)g; f_graph_destroy_calls++; return 0; }}
int hipGraphExecDestroy(void* ge) {{ (void)ge; f_graph_exec_destroy_calls++; return 0; }}
static char f_event_slots[64][64];
static unsigned f_event_slot_idx = 0;
int hipEventCreateWithFlags(void** ev, unsigned flags) {{
    (void)flags; f_event_create_calls++;
    *ev = f_event_slots[(f_event_slot_idx++) & 63u];
    return 0;
}}
int hipEventDestroy(void* ev) {{ (void)ev; f_event_destroy_calls++; return 0; }}
int hipEventRecord(void* ev, void* st) {{
    (void)ev; (void)st; f_event_record_calls++; return 0;
}}
int hipStreamWaitEvent(void* st, void* ev, unsigned flags) {{
    (void)st; (void)ev; (void)flags; f_stream_wait_event_calls++; return 0;
}}
void fake_set_aux_stream(void* st) {{ f_tracked_aux_stream = st; }}
/* Wave 58A D1: pinned host staging (hipHostAlloc/hipHostFree). Each
   allocation gets its own 256-B-aligned slice of a static host block
   (the fake runtime never faults, so reuse-after-wrap is safe). */
static char hblk[128 * 1024 * 1024];
static size_t hoff = 0;
int hipHostAlloc(void** p, size_t n, unsigned flags) {{
    (void)flags; f_host_alloc_calls++;
    hoff = (hoff + 255) & ~(size_t)255;
    if (hoff + n > sizeof(hblk)) hoff = 0;
    *p = hblk + hoff; hoff += n; return 0;
}}
int hipHostFree(void* p) {{ (void)p; f_host_free_calls++; return 0; }}
void fake_reset(void) {{
    f_malloc_calls = f_free_calls = f_stream_create_calls = f_stream_destroy_calls = 0;
    f_module_load_calls = f_module_unload_calls = f_launch_calls = f_device_sync_calls = 0;
    f_htod_calls = f_dtoh_calls = f_last_htod_bytes = f_last_dtoh_bytes = 0;
    f_begin_capture_calls = f_end_capture_calls = f_instantiate_calls = 0;
    f_graph_launch_calls = f_graph_destroy_calls = f_graph_exec_destroy_calls = 0;
    f_host_alloc_calls = f_host_free_calls = 0;
    f_event_create_calls = f_event_destroy_calls = f_event_record_calls = f_stream_wait_event_calls = 0;
    f_stream_sync_calls = f_aux_launch_calls = f_aux_graph_launch_calls = f_aux_stream_sync_calls = 0;
    f_set_device = -1; f_device_sync_fail = 0;
}}
void fake_set_device_sync_fail(int v) {{ f_device_sync_fail = v; }}
long fake_get(const char* name) {{
    if (!strcmp(name, "malloc")) return f_malloc_calls;
    if (!strcmp(name, "free")) return f_free_calls;
    if (!strcmp(name, "stream_create")) return f_stream_create_calls;
    if (!strcmp(name, "stream_destroy")) return f_stream_destroy_calls;
    if (!strcmp(name, "module_load")) return f_module_load_calls;
    if (!strcmp(name, "module_unload")) return f_module_unload_calls;
    if (!strcmp(name, "launch")) return f_launch_calls;
    if (!strcmp(name, "device_sync")) return f_device_sync_calls;
    if (!strcmp(name, "htod")) return f_htod_calls;
    if (!strcmp(name, "dtoh")) return f_dtoh_calls;
    if (!strcmp(name, "last_htod_bytes")) return f_last_htod_bytes;
    if (!strcmp(name, "last_dtoh_bytes")) return f_last_dtoh_bytes;
    if (!strcmp(name, "set_device")) return f_set_device;
    if (!strcmp(name, "begin_capture")) return f_begin_capture_calls;
    if (!strcmp(name, "end_capture")) return f_end_capture_calls;
    if (!strcmp(name, "instantiate")) return f_instantiate_calls;
    if (!strcmp(name, "graph_launch")) return f_graph_launch_calls;
    if (!strcmp(name, "graph_destroy")) return f_graph_destroy_calls;
    if (!strcmp(name, "graph_exec_destroy")) return f_graph_exec_destroy_calls;
    if (!strcmp(name, "host_alloc")) return f_host_alloc_calls;
    if (!strcmp(name, "host_free")) return f_host_free_calls;
    if (!strcmp(name, "event_create")) return f_event_create_calls;
    if (!strcmp(name, "event_destroy")) return f_event_destroy_calls;
    if (!strcmp(name, "event_record")) return f_event_record_calls;
    if (!strcmp(name, "stream_wait_event")) return f_stream_wait_event_calls;
    if (!strcmp(name, "stream_sync")) return f_stream_sync_calls;
    if (!strcmp(name, "aux_launch")) return f_aux_launch_calls;
    if (!strcmp(name, "aux_graph_launch")) return f_aux_graph_launch_calls;
    if (!strcmp(name, "aux_stream_sync")) return f_aux_stream_sync_calls;
    return -999;
}}
"#
        )
    }

    fn fake_get(rt: &HipRuntime, name: &str) -> i64 {
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn(*const std::ffi::c_char) -> std::os::raw::c_long> =
                rt.library().get(b"fake_get").unwrap();
            f(CString::new(name).unwrap().as_ptr())
        }
    }

    fn fake_reset(rt: &HipRuntime) {
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn()> = rt.library().get(b"fake_reset").unwrap();
            f();
        }
    }

    fn fake_set_aux_stream(rt: &HipRuntime, st: *mut std::ffi::c_void) {
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn(*mut std::ffi::c_void)> =
                rt.library().get(b"fake_set_aux_stream").unwrap();
            f(st);
        }
    }

    fn fake_fail_sync(rt: &HipRuntime) {
        unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn(std::os::raw::c_int)> =
                rt.library().get(b"fake_set_device_sync_fail").unwrap();
            f(1);
        }
    }

    /// The 29 manifest entry points, in `GFX1201_BUNDLES` order.
    fn manifest_kernels() -> Vec<&'static str> {
        GFX1201_BUNDLES
            .iter()
            .flat_map(|b| b.expected_kernels.iter().copied())
            .collect()
    }

    /// One fake module per bundle: every bundle loads the same fake path
    /// and resolves its own expected kernels (the fake shim accepts all).
    fn fake_module_specs() -> Vec<(&'static str, Vec<&'static str>)> {
        GFX1201_BUNDLES
            .iter()
            .map(|b| ("fake-bundle.hsaco", b.expected_kernels.to_vec()))
            .collect()
    }

    /// Tiny 212-step plan: the pinned Qwen4-35B-A3B geometry compiles to
    /// exactly 212 steps (root `CONTEXT.md`: "212 launches").
    fn pinned_plan() -> DecodeGraphPlan {
        DecodeGraphPlan::compile(&crate::model::Qwen4ModelConfig::qwen4_35b_a3b(), 1, false)
    }

    /// The Wave 8 WMMA plan: the pinned geometry compiled with the
    /// `r9700_fast(16)` options — the same 212-launch tape with the Wave
    /// 6/7 WMMA MoE pair + the w4 LM head (`forward_plan.rs`).
    fn wmma_pinned_plan() -> DecodeGraphPlan {
        DecodeGraphPlan::compile_with_options(
            &crate::model::Qwen4ModelConfig::qwen4_35b_a3b(),
            crate::forward_plan::DecodeGraphOptions::r9700_fast(16),
        )
    }

    /// CPU-only doorbell for the replay tests: counts rings, never
    /// allocates.
    #[derive(Default)]
    struct CountingDoorbell(std::sync::atomic::AtomicU64);

    impl ferrite_hal::hsa_aql::Doorbell for CountingDoorbell {
        fn ring(&self, write_index: u64) -> Result<(), ferrite_hal::HalError> {
            self.0.store(write_index, std::sync::atomic::Ordering::Release);
            Ok(())
        }
    }

    fn decode_batch(t_tokens: usize) -> StepBatch {
        StepBatch {
            decode: (0..t_tokens)
                .map(|i| crate::scheduler::DecodeRow { req: crate::scheduler::RequestId(i as u64), seq: i as u32 })
                .collect(),
            prefill: vec![],
            t_tokens,
        }
    }

    fn fake_backend(rt: &Arc<HipRuntime>) -> Gfx1201LiveBackend {
        let kernels = LoadedKernelTable::load_from_paths(
            rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        Gfx1201LiveBackend::new(rt.clone(), kernels, 1 << 20).expect("fake backend must build")
    }

    /// Synthetic upload plan carrying every name
    /// [`crate::layer_bindings::ModelWeightBindings::from_upload_plan`]
    /// resolves: 40 trunk layers x the complete Wave 10 trunk tensor set
    /// (8 HC planes, 3 shared-expert planes, router, the kind-specific
    /// GDN/QSA block) + 256 routed experts x 2 entries, embedding, LM
    /// head, output HC globals, the layer-1 PLE value plane, and a
    /// 5-layer DFlash2 block. Every entry is 1 KiB at a 256 B-aligned
    /// offset (resolution only reads names, offsets and tiers).
    fn synthetic_w5_plan() -> WeightUploadPlan {
        use ferrite_weights::{MappingTier, WeightPlacement};
        let mut placements: Vec<WeightPlacement> = Vec::new();
        let mut cursor: u64 = 0;
        let mut push = |name: &str, layer: i32, expert: i32| {
            let off = cursor;
            cursor += 1024;
            placements.push(WeightPlacement {
                entry_idx: placements.len(),
                name: name.to_owned(),
                layer,
                expert,
                tier: MappingTier::VramResident,
                file_offset: 0,
                bytes: 1024,
                vram_offset: Some(off),
            });
        };
        for l in 0..40i32 {
            push(&format!("blk.{l}.attn_hc_inject.weight"), l, -1);
            push(&format!("blk.{l}.attn_hc_norm.weight"), l, -1);
            // Wave 10 Slice B: the remaining HC planes + shared expert.
            for suffix in [
                "attn_hc_down.weight",
                "attn_hc_up.weight",
                "ffn_hc_inject.weight",
                "ffn_hc_norm.weight",
                "ffn_hc_down.weight",
                "ffn_hc_up.weight",
                "ffn_down_shexp.weight",
                "ffn_gate_shexp.weight",
            ] {
                push(&format!("blk.{l}.{suffix}"), l, -1);
            }
            push(
                &format!("blk.{l}.{}", if l % 4 == 3 { "attn_qg.weight" } else { "ssm_inz.weight" }),
                l,
                -1,
            );
            // Wave 10 Slice B: the kind-specific block of the schedule.
            if l % 4 == 3 {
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
                    push(&format!("blk.{l}.{suffix}"), l, -1);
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
                    push(&format!("blk.{l}.{suffix}"), l, -1);
                }
            }
            push(&format!("blk.{l}.ffn_gate_inp.weight"), l, -1);
            push(&format!("blk.{l}.ffn_gate_up_shexp.weight"), l, -1);
            if l == 1 {
                push("blk.1.ple_value.weight", l, -1);
                // Wave 32B: the full blk.1.ple_* set — from_upload_plan
                // resolves `bindings.ple` only when ple_key is present
                // (the exact-trunk graph test dispatches the 5 GPU PLE
                // seam launches and packs their weight arguments).
                push("blk.1.ple_key.weight", l, -1);
                push("blk.1.ple_norm_key.weight", l, -1);
                push("blk.1.ple_norm_query.weight", l, -1);
                push("blk.1.ple_norm_conv.weight", l, -1);
                push("blk.1.ple_conv.weight", l, -1);
            }
            for e in 0..256i32 {
                push(&format!("blk.{l}.ffn_gate_up_exps.{e}.weight"), l, e);
                push(&format!("blk.{l}.ffn_down_exps.{e}.weight"), l, e);
            }
        }
        push("token_embd.weight", -1, -1);
        push("output.weight", -1, -1);
        push("output_hc_norm.weight", -1, -1);
        push("output_hc_up.weight", -1, -1);
        push("output_hc_down.weight", -1, -1);
        for d in 0..5i32 {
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
                push(&format!("dflash.blk.{d}.{suffix}"), 40 + d, -1);
            }
        }
        push("dflash.fc.weight", -1, -1);
        push("dflash.draft_head.weight", -1, -1);
        push("dflash.sel_proj.weight", -1, -1);
        WeightUploadPlan {
            placements,
            vram_total_bytes: cursor,
            ple_table: None,
        }
    }

    #[test]
    fn new_with_bindings_carves_scratch_and_dispatches_per_phase() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        // The fake arena's capacity only bounds the startup carves; the
        // scratch planes (incl. the Tier 2 lora_side_branch working set)
        // plus the control/PLE/samples slices fit 16 MiB.
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            2,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");

        // Startup contract: the arena is frozen, the 35 scratch planes are
        // carved, and the bindings resolve every trunk layer + expert.
        assert!(backend.arena().is_frozen());
        let scratch = backend.scratch().as_ref().expect("scratch carved at startup");
        assert_eq!(scratch.slices().len(), 37);
        for s in scratch.slices() {
            assert_eq!(s.byte_offset % 256, 0, "scratch slice at {} misaligned", s.byte_offset);
        }
        let bindings = backend.bindings().as_ref().expect("bindings resolved at startup");
        assert_eq!(bindings.resolved_layers, 40);
        assert_eq!(bindings.resolved_experts, 10_240);
        assert_eq!(bindings.dflash_layers.len(), 5);
        assert!(bindings.layers[1].ple_proj_w.is_some());

        // Steady state: the per-phase packed dispatch still launches every
        // GPU step and does 0 hipMalloc (the scratch was a startup carve).
        let plan_tape = pinned_plan();
        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        fake_reset(&rt);
        let tokens = backend.execute_step(&batch, &plan_tape, &ple).unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(fake_get(&rt, "malloc"), 0, "steady state does 0 hipMalloc");
        assert_eq!(fake_get(&rt, "launch"), 208, "all GPU steps dispatch");
        drop(backend);
    }

    /// Write one q_proj adapter (rank 4, alpha 8) for the dispatch test.
    fn write_dispatch_adapter(path: &std::path::Path) {
        let seq = |n: usize, seed: u32| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((s >> 8) as f32) / 8_388_608.0 - 0.5
                })
                .collect()
        };
        let a = seq(4 * 128, 7);
        let b = seq(128 * 4, 8);
        let mut data = Vec::new();
        data.extend_from_slice(&a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        data.extend_from_slice(&b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let header = format!(
            "{{\"model.layers.0.self_attn.q_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[4,128],\"data_offsets\":[0,{}]}},\
             \"model.layers.0.self_attn.q_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[128,4],\"data_offsets\":[{},{}]}},\
             \"metadata\":{{\"rank\":\"4\",\"alpha\":\"8\"}}}}",
            a.len() * 4,
            a.len() * 4,
            data.len()
        );
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn active_adapter_routes_side_branch_steps_through_the_kernel() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            2,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");

        // Idle: the pinned tape dispatches with zero side-branch steps.
        let plan = pinned_plan();
        let baseline = plan.steps.len();
        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        fake_reset(&rt);
        backend.execute_step(&batch, &plan, &ple).unwrap();
        let idle_launches = fake_get(&rt, "launch");
        assert_eq!(idle_launches, 208);

        // Active adapter: the runtime extends the tape with one
        // LoraSideBranch step per mapped module; every step routes
        // through ferrite_lora_side_branch_v1 (the fake shim counts the
        // launches; the descriptor slot stays zero-filled -> inert).
        let path = std::env::temp_dir().join("ferrite_lora_dispatch_test.safetensors");
        write_dispatch_adapter(&path);
        let mut lora = crate::lora_runtime::LoraRuntime::new();
        lora.load_adapter("dpo", &path).unwrap();
        lora.activate("dpo").unwrap();
        let mut extended = plan.clone();
        lora.extend_plan(&mut extended);
        let added = extended.steps.len() - baseline;
        assert_eq!(added, 1, "one q_proj module -> one side-branch step");
        assert!(extended.steps[baseline..]
            .iter()
            .all(|s| s.phase == PlanPhase::LoraSideBranch
                && s.kernel == crate::lora_runtime::LORA_SIDE_BRANCH_KERNEL));
        fake_reset(&rt);
        backend.execute_step(&batch, &extended, &ple).unwrap();
        assert_eq!(
            fake_get(&rt, "launch"),
            idle_launches + added as i64,
            "the active adapter routes one side-branch launch per module"
        );

        // Deactivate: the idle tape is zero-overhead again.
        lora.deactivate();
        fake_reset(&rt);
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(fake_get(&rt, "launch"), idle_launches);
        drop(backend);
    }

    #[test]
    fn all_39_entry_points_load_and_resolve() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let names = manifest_kernels();
        // Wave 28B (+10) + Wave 30A (+5) + Wave 30B (+6) + Wave 32A (+3:
        // the GDN recurrent/conv spec twins + the spec state restore) +
        // Wave 32B (+4: the batched HC gate companions + the slot-plane
        // Wave 34A (+1: the TT = 16 trellis twin) +
        // Wave 33B (+6: the conv/select drafter set) +
        // Wave 35B (+1: the DraftHeadQ2 rerank) +
        // Wave 37A (+2: the unified WMMA trellis kernel + the 8-wave
        // split-K grouped gate_up twin) +
        // Wave 38B (+1: the per-seq spec snapshot restore) +
        // Wave 39A (+2: the batched-C draft head + the batched-C selector
        // walk) +
        // Wave 39C (+1: the scalar bf16 batched twin for the crossover
        // routing; +1: the scalar lm_head batched twin for the width
        // routing) + Wave 40A (+2: the anchor-replay commit kernel and
        // Wave 40B (+1: the batched-t bf16 GEMM for the C-sequence trunk)
        // + Wave 48A (+1: the fused router+builder twin, +1: the E = 32
        // snap7 spec twin) + Wave 50A (+3: the wg32/wg16 decoupled
        // gate_up twins + the fwht128 quant epilogue) + Wave 51A (+2:
        // the batched BF16 WMMA HC gate twins) + Wave 55A (+3: the
        // dual-M-tile TrellisU5 / LM head / MoE builder T > 16 twins)
        // + Wave 56A (+1: the fused HC read) + Wave 59A (+1: the
        // 2-exchange GDN conv+recurrent spec twin) + Wave 60A (+3: the
        // persistent gate_up/down compaction twins + the N_TILE = 128
        // down twin) + Wave 65A (+3: unit repack + dotrun gate_up/down)
        // + Wave 66A/67A (+3: TrellisU5 unit repack + w66 WMMA / t32)
        // + Wave 71A (+2: 3-phase fused write+grouped_rmsnorm+hc_read BF16 & F32-slots)
        // + Wave 71B (+1: fused GDN conv+recurrent+norm_gate_had_i8 spec kernel)
        // + Wave 75A (+2: listed draft-head entry points)
        // + Wave 75B (+3: i8 -> 6+2 bit-plane repack + screened LM head screen/exact)
        // + Wave 75D (+6: HC MALL prefetch x2 + dotrun MALL prefetch x2 + pk_moe x2)
        // + Wave 79C (+1: 4-wave split-KV exact QSA attention)
        // + Wave 80  (+5: real QSA block indexer: qk_proj, qnorm_rope, bkey_update, score_pages, select_top512)
        // + Wave 81  (+4: qsa_qk_proj_bf16_wmma, qsa_score_pages_bf16_wmma, w81_gdn_prefill_fused, w81_attn_qsa_exact_gqa8_i8)
        // + Wave 81P2 (+9: w81_attn_qsa_exact_gqa8_wmma_i8, w81_hc_down_inj_fp8_wmma_{t32,lds}, w81_hc_up_mix_quant_i8_wmma_t32, w81_dense_i8_proj_{bf16,f32}_t64, w81_trellis_u5_wmma_t64, w81_moe_build_groups_m16_fast, w81_gdn_prefill_splitv)
        // + Wave 81P3 (+6: w81_moe_dotrun_gu_kw1[_pf], w81_attn_qsa_pair_i8, w81_gdn_wy_{prep,kkt,scan}_c64)
        // + Wave 82   (+3: w82_moe_build_groups_m64_fast, w82_moe_dotrun_{gu,dn}_m64)
        // + Wave 83   (+18: router_wmma_t16, trellis_u5_decode_i8, dense_i8_{bf16,f32,rowscale}_t128, dense_bf16_wmma_t32, shexp_t64, hc_{down,up}_t64, hc_write_1cta, qsa_sel_{local,merge}, qsa_qk_t64, qsa_pair_splitkv_{i8,combine}, moe_m128 x3)
        // + Wave 84   (+12: qsa_select_top512_1024, hc_write_f32_combined_rmsnorm_1cta, hc_write_residual_f32_combined, hc_pf2_prep_fp8, hc_down_inj_pf2, hc_up_mix_pf3, hc_quant_rows_i8, moe_dotrun_gu_m{128,64}_split_bf16, moe_gu_bf16_silu_fwht128_quant_i8, moe_dotrun_dn_m{128,64}_atomic)
        // + Wave 85   (+8: w85_hc_pf2_prep_fp8, w85_hc_down_inj_pf2_bal, w85_hc_down_reduce, w85_hc_up_mix_pf4_quant_i8, w85_moe_dotrun_dn_m{128,64}_bf16, w85_hc_write_bf16_slots_rmsnorm_1cta, w85_hc_write_residual_bf16_slots)
        // + Wave 86   (+1: w86_hc_enter_broadcast_bf16)
        // + Wave 87   (+7: w87_hc_write_bf16_slots_scale_1cta, w87_hc_write_attn_scale_1cta, w87_hc_grouped_rmsnorm_scale_only, w87_hc_down_inj_pf2_bal_nonorm, w87_hc_up_mix_pf4_quant_i8_nonorm, w87_lm_head_reduce_argmax, w87_dflash_cross_self_attn_gqa8_h128)
        // + Wave 88   (+12: w88_hc_pf2_prep_fp8_norm, w88_hc_down_inj_pf2_bal_folded, w88_moe_dotrun_gu_m128_split_bf16, w88_moe_dotrun_dn_m128_bf16_nt, w88_moe_dotrun_dn_m128_pk_bf16_atomic, w88_hc_write_bf16_slots_scale_1cta_nt, w88_dense_i8_{proj_bf16,proj_f32,rowscale}_t128, w88_attn_qsa_pair_i8_lds, w88_gdn_wy_scan_c64_v4, w88_lm_head_reduce_topk64)
        // + Wave 89   (+2: w89_dflash_cross_self_attn_gqa8_splitkv, w89_dflash_splitkv_combine_fwht_i8)
        // + Wave 90   (+11: 8 trunk kernels + 3 drafter conv fusions)
        // + Wave 91   (+4: w91_shexp_gate_up_silu_wmma_t16, w91_shexp_fwht_down_f32_wmma_t16, w91_dense_bf16_proj_wmma_t16, w91_router_topk8_wmma_fused_buildgrp)
        // + Wave 92   (+11: 4 qsa indexer + 3 usel prefill + 4 pk_moe_lowt / moe_prefetch)
        // + Wave 97   (+13: shared dynamic paged QSA KV + compacted-slot PLE continuous batching)
        // + Tier 3A   (+3: i4r exact attention serial / split-KV / multiseq)
        // + Tier 3A completion (+2: i4r exact KV store single / multiseq)
        // + Ferrite v0.3 Tier 2 (+1: ferrite_lora_side_branch_v1).
        // -> 283 entry points.
        assert_eq!(names.len(), 283, "the manifest carries 283 entry points");
        let table = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("load_from_paths must resolve every entry point");
        assert_eq!(table.len(), 283);
        assert!(!table.is_empty());
        for name in &names {
            let func = table.kernel(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!func.handle().is_null(), "{name} resolved to a null handle");
        }
        // An unknown name is an error, not a silent null.
        assert!(table.kernel("ferrite_not_a_kernel").is_err());
        // Every bundle loaded exactly one module guard.
        assert_eq!(table.modules().len(), GFX1201_BUNDLES.len());
    }

    #[test]
    fn arena_freezes_and_steady_state_does_zero_hip_malloc() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let mut backend = fake_backend(&rt);
        // Startup: one arena hipMalloc + one stream create; nothing else.
        assert_eq!(fake_get(&rt, "malloc"), 1);
        assert_eq!(fake_get(&rt, "stream_create"), 1);
        assert!(backend.arena().is_frozen());
        assert!(rt.counters.is_frozen());
        // The frozen arena rejects further carves (steady-state contract).
        assert!(matches!(
            backend.arena_mut().carve_f32(4),
            Err(ferrite_hal::HalError::SteadyStateAlloc { .. })
        ));

        // Steady state: execute_step does 0 hipMalloc.
        let plan = pinned_plan();
        let batch = decode_batch(2);
        fake_reset(&rt);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        let tokens = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens.len(), 2, "one token per scheduled row");
        assert_eq!(fake_get(&rt, "malloc"), 0, "steady state does 0 hipMalloc");
        // The frozen counters never grew.
        let mallocs_before = rt.counters.malloc_count();
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(rt.counters.malloc_count(), mallocs_before);
    }

    #[test]
    fn execute_step_dispatches_all_212_steps_and_syncs_fail_stop() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let mut backend = fake_backend(&rt);
        let plan = pinned_plan();
        assert_eq!(plan.counts.total_launches, 212, "the pinned plan carries 212 steps");
        let gpu_steps = plan
            .steps
            .iter()
            .filter(|s| {
                !matches!(
                    s.phase,
                    PlanPhase::PlePrefetch | PlanPhase::PleInjectH2d | PlanPhase::DflashContext
                        | PlanPhase::DflashQuery
                )
            })
            .count();
        assert_eq!(gpu_steps, 208, "212 steps minus 4 host/H2D steps");

        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];

        // Happy path: every GPU step launches once; the control block and
        // the PLE vector cross H2D; one device synchronize; one D2H readback.
        fake_reset(&rt);
        let tokens = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(fake_get(&rt, "launch"), gpu_steps as i64);
        assert_eq!(fake_get(&rt, "device_sync"), 1);
        assert_eq!(fake_get(&rt, "htod"), 2, "control block + PLE injection H2D");
        assert_eq!(fake_get(&rt, "dtoh"), 1, "sampled token readback");
        // H2D order: the control block goes first; with a non-empty PLE
        // vector the injection copy is last. The fake records only the
        // LAST H2D size.
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (PLE_INJECT_WORDS * std::mem::size_of::<f32>()) as i64,
            "the PLE injection vector is the last H2D copy"
        );
        assert_eq!(
            fake_get(&rt, "last_dtoh_bytes"),
            (2 * std::mem::size_of::<u32>()) as i64
        );
        assert_eq!(backend.steps(), 1);
        // Empty PLE vector: the injection H2D is skipped, so the only (and
        // last) H2D copy is the 64 B control block.
        fake_reset(&rt);
        backend.execute_step(&batch, &plan, &[]).unwrap();
        assert_eq!(fake_get(&rt, "htod"), 1, "only the control block crosses H2D");
        assert_eq!(fake_get(&rt, "last_htod_bytes"), 64, "the control block is 64 B");
        assert_eq!(fake_get(&rt, "launch"), gpu_steps as i64, "the tape still dispatches");
        // The tape cache recorded one packet per GPU dispatch, keyed by T.
        assert_eq!(backend.tape_len(2), gpu_steps);
        assert_eq!(backend.tape_len(1), 0, "other batch widths stay uncached");

        // A second step with the same batch_t reuses the cached tape.
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(backend.tape_len(2), gpu_steps, "the cached tape is not re-recorded");

        // Fail-stop path: a failed hipDeviceSynchronize marks every RAII
        // guard faulted, so the drops skip release.
        fake_reset(&rt);
        fake_fail_sync(&rt);
        let err = backend.execute_step(&batch, &plan, &ple);
        assert!(
            matches!(err, Err(EngineError::Hal(ferrite_hal::HalError::Hip { op: "hipDeviceSynchronize", .. }))),
            "sync failure surfaces as EngineError::Hal, got {err:?}"
        );
        // Drop the backend: faulted guards skipped their release calls.
        drop(backend);
        assert_eq!(fake_get(&rt, "stream_destroy"), 0, "faulted stream skips destroy");
        assert_eq!(fake_get(&rt, "module_unload"), 0, "faulted modules skip unload");
        assert_eq!(fake_get(&rt, "free"), 0, "faulted arena skips hipFree");
    }

    // -- Wave 8 Slice B: WMMA plan execution + AQL tape replay -------------

    #[test]
    fn wmma_plan_executes_with_exact_names_and_dims() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let t = 16; // the r9700_fast batched-throughput band
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            t,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");

        let plan = wmma_pinned_plan();
        assert_eq!(plan.counts.total_launches, 212, "the WMMA plan carries 212 steps");
        assert_eq!(plan.steps.len(), 212);

        let batch = decode_batch(t);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        fake_reset(&rt);
        let tokens = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens.len(), t, "one token per scheduled row");
        assert_eq!(fake_get(&rt, "malloc"), 0, "steady state does 0 hipMalloc");

        // 212 plan dispatches = 208 GPU launches + 4 host/H2D steps.
        let gpu_steps: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| {
                !matches!(
                    s.phase,
                    PlanPhase::PlePrefetch | PlanPhase::PleInjectH2d | PlanPhase::DflashContext
                        | PlanPhase::DflashQuery
                )
            })
            .collect();
        assert_eq!(gpu_steps.len(), 208);
        assert_eq!(fake_get(&rt, "launch"), 208, "all GPU steps dispatch");
        assert_eq!(fake_get(&rt, "device_sync"), 1);

        // Steady state: a second step reuses the recorded tape and
        // re-tracks its exact packet count (Wave 8 Slice B replay hook).
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(backend.tape_packet_count(), 208, "exact tape packet count");
        assert_eq!(backend.tape_len(t), 208);

        // Exact WMMA kernel names + grid/block dims: zip the GPU steps with
        // the tape packets (one packet per GPU dispatch, plan order).
        // `new_zero_spill` stores grid_size_* as grid * block (total threads).
        let tape = backend.tape(t).expect("tape recorded");
        assert_eq!(tape.packets.len(), 208);
        let mut wmma_moe = 0;
        let mut router = 0;
        let mut lm_head = 0;
        for (step, pkt) in gpu_steps.iter().zip(tape.packets.iter()) {
            assert_eq!(pkt.private_segment_size, 0, "zero-spill invariant");
            match step.kernel {
                "ferrite_wmma_moe_trellis_u4_i8" => {
                    wmma_moe += 1;
                    assert_eq!(pkt.workgroup_size_x, 128, "WMMA MoE block = 128");
                    // Wave 11 grid [8, n_slots, 1] = [8, T*8, 1], block
                    // [128, 1, 1]: new_zero_spill stores grid_size_x =
                    // grid[0]*block[0] = 1024, grid_size_y =
                    // grid[1]*block[1] = T*8 = 128.
                    assert_eq!(pkt.grid_size_x, 8 * 128);
                    assert_eq!(pkt.grid_size_y, (t as u32) * 8);
                }
                "ferrite_wmma_moe_w4nl_down_i8" => {
                    wmma_moe += 1;
                    assert_eq!(pkt.workgroup_size_x, 128, "WMMA MoE block = 128");
                    // grid [hidden / 64, n_slots, 1] = [32, T*8, 1], block
                    // 128 (Wave 14 Slice C: the top-k factor was missing).
                    assert_eq!(pkt.grid_size_x, 32 * 128);
                    assert_eq!(pkt.grid_size_y, (t as u32) * 8);
                }
                "ferrite_router_topk8_fused" => {
                    router += 1;
                    // Wave 44A: the router re-bodies at 1024 threads (the
                    // w44a_probe leg R measured 0.54-0.57x at every T).
                    assert_eq!(pkt.workgroup_size_x, 1024, "Wave 44A router block = 1024");
                }
                "ferrite_lm_head_w4_vocab" => {
                    lm_head += 1;
                    assert_eq!(pkt.workgroup_size_x, 256, "LM head block = 256");
                }
                _ => {}
            }
        }
        assert_eq!(wmma_moe, 80, "40 trellis gate_up + 40 w4nl down dispatches");
        assert_eq!(router, 40);
        assert_eq!(lm_head, 1, "the w4 LM head dispatches once");
        // The scalar MoE kernels never appear in the WMMA plan tape.
        assert!(!gpu_steps.iter().any(|s| s.kernel == "ferrite_moe_iqr_gate_up_silu_had_i8"));
        drop(backend);
    }

    #[test]
    fn wmma_kernel_grid_dims_and_blocks_are_exact() {
        // Exact grids (Wave 11 Slice C): trellis one workgroup per 64-column
        // group x slot ([8, T*8, 1] = 64 workgroups at T = 1), w4nl down one
        // workgroup per 64 hidden rows x slot, the persistent FP8 gemm the
        // fixed 512-workgroup 64-CU grid.
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_u4_i8", 16), [8, 128, 1]);
        // Wave 14 Slice C fix: the down grid carries the top-k factor too
        // ([32, T * 8, 1], the bench parity grid), not [32, T, 1].
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_w4nl_down_i8", 16), [32, 128, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_fp8_gemm_64cu", 16), [512, 1, 1]);
        // Every other kernel keeps the batch-scaled 1-D grid; T = 0 clamps.
        assert_eq!(kernel_grid_dims("ferrite_router_topk8_fused", 16), [16, 1, 1]);
        assert_eq!(kernel_grid_dims("ferrite_hc_read_rmsnorm_had_i8", 0), [1, 1, 1]);

        // Blocks (Wave 11): router 512 (16 waves); QSA decode 128 (4-wave
        // split, 64 waves across 64 CUs at T = 1); WMMA MoE + FP8 gemm = 128;
        // LM head = 256.
        assert_eq!(kernel_block_threads("ferrite_wmma_moe_trellis_u4_i8"), 128);
        assert_eq!(kernel_block_threads("ferrite_wmma_moe_w4nl_down_i8"), 128);
        assert_eq!(kernel_block_threads("ferrite_wmma_fp8_gemm_64cu"), 128);
        // Wave 44A: the router re-bodies at 1024 threads (32 waves; the
        // w44a_probe leg R measured 0.67-0.69x at every T, bit-exact).
        assert_eq!(kernel_block_threads("ferrite_router_topk8_fused"), 1024);
        assert_eq!(kernel_block_threads("ferrite_attn_qsa_decode_h256_gqa8_bs4_i8"), 128);
        assert_eq!(kernel_block_threads("ferrite_lm_head_w4_vocab"), 256);
        // Wave 10 Slice A dense trunk kernels: 8-wave blocks = 256 threads.
        assert_eq!(kernel_block_threads("ferrite_dense_i8_proj_bf16"), 256);
        assert_eq!(kernel_block_threads("ferrite_shexp_i8_gate_up_silu_had"), 256);
        assert_eq!(kernel_block_threads("ferrite_dense_bf16_proj"), 256);

        // Wave 30A: the five batched dense companions are 256-thread
        // kernels (the shexp gate_up twin runs 16 waves = 512) in BOTH
        // block-thread tables, and the exact geometry tiles them
        // `grid.y = ceil(T / 8)` while the per-token twins keep `grid.y = T`.
        for name in [
            "ferrite_dense_i8_proj_bf16_batched",
            "ferrite_dense_i8_proj_f32_batched",
            "ferrite_dense_i8_proj_bf16_batched_scalar",
            "ferrite_shexp_i8_gate_up_silu_had_batched",
            "ferrite_shexp_i8_gate_up_silu_had_fused",
            "ferrite_dense_trellis_u5_proj_bf16_batched",
            "ferrite_dense_trellis_u5_proj_bf16_batched_t16",
            "ferrite_dense_trellis_u5_proj_bf16_wmma",
            "ferrite_lm_head_i8_argmax_batched",
            // Wave 55A: the dual-M-tile (T_TILE = 32) twins are batched
            // companions too (256-thread blocks, trailing t_total).
            "ferrite_dense_trellis_u5_proj_bf16_wmma_t32",
            // Wave 66A / 67A: unit-tiled SWAR TrellisU5 WMMA twins.
            "ferrite_w66_trellis_u5_wmma",
            "ferrite_w66_trellis_u5_wmma_t32",
            "ferrite_w81_dense_i8_proj_bf16_t64",
            "ferrite_w81_dense_i8_proj_f32_t64",
            "ferrite_w81_trellis_u5_wmma_t64",
            "ferrite_w81_hc_down_inj_fp8_wmma_t32",
            "ferrite_w81_hc_up_mix_quant_i8_wmma_t32",
            "ferrite_lm_head_i8_argmax_batched_t32",
            "ferrite_lm_head_i8_argmax_batched_scalar",
            // Wave 43A: the two re-bodied HC companions are 256-thread
            // kernels in BOTH block tables (up_mix T_TILE = 4, shexp
            // WMMA T_TILE = 16).
            "ferrite_hc_up_mix_quant_i8_batched",
            "ferrite_hc_down_inj_fp8_batched",
        ] {
            assert!(is_batched_dense_kernel(name), "{name} is a batched companion");
            let expect = 256u32;
            assert_eq!(kernel_block_threads(name), expect, "{name} lean-table block");
            assert_eq!(exact_kernel_block_threads(name), expect, "{name} exact-table block");
        }
        assert!(!is_batched_dense_kernel("ferrite_dense_i8_proj_bf16"));
        assert!(!is_batched_dense_kernel("ferrite_lm_head_w4_vocab"));
        let cfg_w30a = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let off_w30a = exact_offsets(&cfg_w30a, 32);
        for t in [2usize, 5, 8, 16] {
            let step = KernelStep {
                ordinal: 0,
                kernel: "ferrite_lm_head_i8_argmax_batched",
                phase: PlanPhase::ExactLmHead,
                layer: None,
            };
            let (grid, block, _) = exact_dispatch_geometry(&step, t, 32, &off_w30a, 1);
            // Wave 39C: the WMMA batched LM head tiles 128 vocab rows per
            // 8-wave block (grid x = ceil(vocab / 128)) and 16 tokens per
            // grid.y row; the scalar single keeps [n_chunks32, T, 1].
            assert_eq!(
                grid,
                [LM_HEAD_N_CHUNKS_128 as c_uint, (t as c_uint).div_ceil(16), 1],
                "T={t}"
            );
            assert_eq!(block, [256, 1, 1]);
            let twin = KernelStep {
                ordinal: 0,
                kernel: "ferrite_lm_head_i8_argmax",
                phase: PlanPhase::ExactLmHead,
                layer: None,
            };
            let (grid_twin, _, _) = exact_dispatch_geometry(&twin, t, 32, &off_w30a, 1);
            assert_eq!(grid_twin, [LM_HEAD_N_CHUNKS as c_uint, t as c_uint, 1], "T={t} twin");
        }

        // The WMMA plan names resolve through the manifest map unchanged.
        assert_eq!(manifest_kernel_name("ferrite_wmma_moe_trellis_u4_i8"), "ferrite_wmma_moe_trellis_u4_i8");
        assert_eq!(manifest_kernel_name("ferrite_wmma_moe_w4nl_down_i8"), "ferrite_wmma_moe_w4nl_down_i8");
        assert_eq!(manifest_kernel_name("ferrite_lm_head_w4_vocab"), "ferrite_lm_head_w4_vocab");
    }

    #[test]
    fn w58a_fused_gdn_conv_recurrent_geometry_is_128_threads() {
        // The w58a-fix regression: `ferrite_w58_gdn_conv_recurrent_spec` had no
        // entry in the exact block-thread table, so the T=8 spec verify
        // launched the four-wave body with the 32-thread default (one wave:
        // 96 of 128 state channels + most of s_conv left unwritten ->
        // garbage live output, 0% draft acceptance). Pin the production
        // geometry for BOTH dispatch paths (the chain grid and the
        // multiseq grid.z override share this block).
        assert_eq!(
            exact_kernel_block_threads("ferrite_w58_gdn_conv_recurrent_spec"),
            128
        );
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let step = KernelStep {
            ordinal: 0,
            kernel: "ferrite_w58_gdn_conv_recurrent_spec",
            phase: PlanPhase::ExactGdnRecurrent,
            layer: Some(0),
        };
        let (grid, block, _) = exact_dispatch_geometry(&step, 8, 32, &off, 1);
        assert_eq!(grid, [2, 32, 1], "E = 16 chain geometry");
        assert_eq!(block, [128, 1, 1], "four-wave block");
    }

    #[test]
    fn w71b_fused_gdn_conv_recurrent_norm_gate_had_geometry_is_256_threads() {
        assert_eq!(
            exact_kernel_block_threads("ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"),
            256
        );
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let step = KernelStep {
            ordinal: 0,
            kernel: "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec",
            phase: PlanPhase::ExactGdnRecurrent,
            layer: Some(0),
        };
        let (grid1, block1, _) = exact_dispatch_geometry(&step, 8, 32, &off, 1);
        assert_eq!(grid1, [32, 1, 1], "C = 1 spec geometry");
        assert_eq!(block1, [256, 1, 1], "eight-wave block");
        let (grid4, block4, _) = exact_dispatch_geometry(&step, 32, 32, &off, 4);
        assert_eq!(grid4, [32, 1, 4], "C = 4 spec geometry");
        assert_eq!(block4, [256, 1, 1], "eight-wave block");
    }

    #[test]
    fn wmma_pack_phase_args_matches_the_kernel_signatures() {
        // Exact argument packing for the three WMMA kernels
        // (ferrite_wmma_fp8_gemm.hip / ferrite_wmma_moe_down.hip): 10 / 10 / 8 args.
        let mut args = KernelArgs::new();
        let step = KernelStep {
            ordinal: 0,
            kernel: "ferrite_wmma_moe_trellis_u4_i8",
            phase: PlanPhase::MoeGateUp,
            layer: Some(0),
        };
        pack_phase_args(
            &mut args, &step, 16, 0x1000, 0x2000, 0x7F00_0000_0000, 0, None, None,
        );
        // No scratch/bindings: the placeholder quad (4 args) is the floor;
        // with both pieces present the trellis kernel packs exactly 10.
        assert_eq!(args.count(), 4);

        // The exact 10-arg lists need scratch + bindings; carve a minimal
        // pair over a standalone planner (the GDN state planes alone are
        // 2 x 1 MiB; the Wave 9 LM head partials add ~1 MiB at T = 16).
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(16 << 20);
        let scratch = ActivationScratchLayout::carve(&mut planner, &cfg, 16).unwrap();
        let bindings = ModelWeightBindings {
            vram_base: 0x7F00_0000_0000,
            layers: vec![
                crate::layer_bindings::LayerWeightAddrs {
                    layer: 0,
                    hc_alpha: 0xA000,
                    norm_w: 0xA800,
                    attn_or_gdn_w: 0xB000,
                    router_w: 0xC000,
                    moe_gate_up_base: 0xD000,
                    moe_down_base: 0xE000,
                    shared_exp_w: 0xE800,
                    ple_proj_w: None,
                    // Wave 10 Slice B fields default (this test only packs
                    // argument counts; it never reads the new planes).
                    ..Default::default()
                };
                40
            ],
            embed_tokens: 0xF000,
            lm_head: 0x1_0000,
            dflash_fc: 0,
            dflash_draft_head: 0,
            dflash_sel_proj: 0,
            dflash_layers: vec![],
            resolved_experts: 10_240,
            resolved_layers: 40,
            ..Default::default()
        };

        let mut args = KernelArgs::new();
        pack_phase_args(
            &mut args, &step, 16, 0x1000, 0x2000, 0x7F00_0000_0000, 0,
            Some(&scratch), Some(&bindings),
        );
        assert_eq!(args.count(), 10, "ferrite_wmma_moe_trellis_u4_i8 packs 10 args");

        let down = KernelStep {
            ordinal: 1,
            kernel: "ferrite_wmma_moe_w4nl_down_i8",
            phase: PlanPhase::MoeDown,
            layer: Some(0),
        };
        let mut args = KernelArgs::new();
        pack_phase_args(
            &mut args, &down, 16, 0x1000, 0x2000, 0x7F00_0000_0000, 0,
            Some(&scratch), Some(&bindings),
        );
        assert_eq!(args.count(), 10, "ferrite_wmma_moe_w4nl_down_i8 packs 10 args");

        // The persistent FP8 gemm: the exact 8-arg list of
        // ferrite_wmma_fp8_gemm.hip (w_fp8, x_fp8, x_scales, w_scales, out,
        // n_tokens, k_dim, n_dim) — packed through the real kernel-name
        // route, not a manual push.
        let gemm = KernelStep {
            ordinal: 2,
            kernel: "ferrite_wmma_fp8_gemm_64cu",
            phase: PlanPhase::HcRead,
            layer: Some(0),
        };
        let mut args = KernelArgs::new();
        pack_phase_args(
            &mut args, &gemm, 16, 0x1000, 0x2000, 0x7F00_0000_0000, 0,
            Some(&scratch), Some(&bindings),
        );
        assert_eq!(args.count(), 8, "ferrite_wmma_fp8_gemm_64cu packs 8 args");
    }

    #[test]
    fn replay_tape_into_ring_replays_the_whole_tape_zero_alloc() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let mut backend = fake_backend(&rt);
        let plan = wmma_pinned_plan();
        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];

        // Step 1 records the tape (208 GPU packets); step 2 is steady state.
        backend.execute_step(&batch, &plan, &ple).unwrap();
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(backend.tape_packet_count(), 208);
        assert_eq!(backend.aql_tape_replays(), 0, "no replay yet");

        // Replay into a synthetic ring: all recorded packets publish, the
        // ring allocates nothing per packet, the counter increments.
        let mut ring = AqlRingWriter::new(256);
        let doorbell = CountingDoorbell::default();
        let replayed = backend.replay_tape_into_ring(2, &mut ring, &doorbell).unwrap();
        assert_eq!(replayed, 208, "every recorded AQL packet replays");
        assert_eq!(ring.write_index(), 208);
        assert_eq!(
            doorbell.0.load(std::sync::atomic::Ordering::Acquire),
            208,
            "the doorbell carries the final write index"
        );
        assert_eq!(backend.aql_tape_replays(), 1);

        // A second replay appends (monotonic write index) and counts again.
        let replayed2 = backend.replay_tape_into_ring(2, &mut ring, &doorbell).unwrap();
        assert_eq!(replayed2, 208);
        assert_eq!(ring.write_index(), 416);
        assert_eq!(backend.aql_tape_replays(), 2);

        // The replayed packets carry the recorded dims (zero-spill packets).
        assert_eq!(ring.slot(0).private_segment_size, 0);

        // No HSA ring attached: the mode stays the clean HIP fallback.
        assert_eq!(backend.mode(), AqlDispatchMode::HipStream);
        assert!(matches!(
            backend.replay_tape_into_ring(7, &mut ring, &doorbell),
            Err(RuntimeError::TapeNotRecorded { batch_t: 7 })
        ));
        backend.set_mode(AqlDispatchMode::AqlRing);
        assert_eq!(backend.mode(), AqlDispatchMode::AqlRing);
        drop(backend);
    }

    // -- Wave 9 Slice C: stage-2 argmax + closed-loop decode step ----------

    #[test]
    fn reduce_lm_head_partials_full_vocab_scale() {
        // Pinned Qwen4-35B-A3B vocab: 248,077 words -> 7,753 chunks of 32.
        let vocab: u32 = 248_077;
        let n = vocab.div_ceil(32) as usize;
        assert_eq!(n, 7_753);
        let mut logits = vec![0.0f32; n];
        let mut ids: Vec<i32> = (0..n as i32).map(|c| c * 32).collect();

        // Winner in the LAST chunk (id 248,076 is the vocab tail).
        logits[n - 1] = 9.5;
        ids[n - 1] = 248_076;
        assert_eq!(reduce_lm_head_partials(&logits, &ids, vocab).unwrap(), (248_076, 9.5));

        // Exact tie: strict `>` in ascending chunk order keeps the earlier
        // chunk, so the lowest vocab id wins (GPU kernel contract).
        logits[10] = 9.5;
        ids[10] = 320;
        assert_eq!(reduce_lm_head_partials(&logits, &ids, vocab).unwrap(), (320, 9.5));

        // NaN logits are skipped.
        logits[10] = f32::NAN;
        assert_eq!(reduce_lm_head_partials(&logits, &ids, vocab).unwrap(), (248_076, 9.5));
        // Negative ids are skipped.
        logits[10] = 100.0;
        ids[10] = -5;
        assert_eq!(reduce_lm_head_partials(&logits, &ids, vocab).unwrap(), (248_076, 9.5));
        // Out-of-range ids (>= vocab_size) are skipped.
        ids[10] = 248_077;
        assert_eq!(reduce_lm_head_partials(&logits, &ids, vocab).unwrap(), (248_076, 9.5));

        // Length mismatches error, never silently truncate.
        assert!(matches!(
            reduce_lm_head_partials(&logits[..n - 1], &ids[..n - 1], vocab),
            Err(RuntimeError::PartialLengthMismatch { expected: 7_753, .. })
        ));
        assert!(matches!(
            reduce_lm_head_partials(&logits, &ids[..n - 1], vocab),
            Err(RuntimeError::PartialLengthMismatch { .. })
        ));

        // No valid candidate at all: every partial filtered.
        let all_nan: Vec<f32> = vec![f32::NAN; n];
        assert!(matches!(
            reduce_lm_head_partials(&all_nan, &ids, vocab),
            Err(RuntimeError::NoValidCandidate)
        ));
        let all_bad_ids: Vec<i32> = vec![-1; n];
        assert!(matches!(
            reduce_lm_head_partials(&logits, &all_bad_ids, vocab),
            Err(RuntimeError::NoValidCandidate)
        ));
    }

    #[test]
    fn inject_token_embeddings_needs_scratch_and_uploads_exact_bytes() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        // The no-scratch route (plain `new`) rejects injection cleanly.
        let mut plain = fake_backend(&rt);
        let emb = vec![0x3F80u16; 2048];
        assert!(matches!(
            plain.inject_token_embeddings_h2d(&[&emb]),
            Err(RuntimeError::NoScratch)
        ));
        drop(plain);

        // The bindings route stages branch 0 + zeroed branches 1..3 and
        // crosses exactly n * hc_count * hidden * 2 bytes in ONE H2D.
        // Fresh runtime: the plain backend above froze its alloc counters.
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            4,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");
        fake_reset(&rt);
        let embs: Vec<Vec<u16>> = (0..2).map(|t| vec![0x3F80u16 + t as u16; 2048]).collect();
        let refs: Vec<&[u16]> = embs.iter().map(|e| e.as_slice()).collect();
        backend.inject_token_embeddings_h2d(&refs).unwrap();
        assert_eq!(fake_get(&rt, "htod"), 1, "one batched embedding H2D");
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (2 * 4 * 2048 * 2) as i64,
            "branch 0 embedding + zeroed branches 1..3 per token"
        );
        // Wrong row width is rejected before any DMA.
        let short = vec![0u16; 1024];
        assert!(matches!(
            backend.inject_token_embeddings_h2d(&[&short]),
            Err(RuntimeError::EmbedWidthMismatch { got: 1024, expected: 2048, .. })
        ));
        drop(backend);
    }

    #[test]
    fn execute_decode_step_with_embeddings_closes_the_loop_zero_alloc() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let n = cfg.vocab_size.div_ceil(32); // 7,753 chunks
        assert_eq!(n, 7_753);
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            4,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");

        // Seed the (fake) device LM head partial planes so the D2H leg
        // returns a known stage-1 result: token 0 peaks at id 40,000
        // (logit 7.25, chunk 1250); token 1 ties at logit 3.0 between
        // chunk 4 (id 128) and chunk 9 (id 300) — the lower id must win.
        let (logits_off, ids_off) = {
            let s = backend.scratch().as_ref().unwrap();
            (s.lm_head_logits.byte_offset, s.lm_head_ids.byte_offset)
        };
        let mut lbytes = vec![0u8; 2 * n * 4];
        let mut ibytes = vec![0u8; 2 * n * 4];
        for t in 0..2usize {
            for c in 0..n {
                ibytes[t * n * 4 + c * 4..][..4].copy_from_slice(&((c as i32) * 32).to_le_bytes());
            }
        }
        lbytes[1250 * 4..][..4].copy_from_slice(&7.25f32.to_le_bytes());
        ibytes[1250 * 4..][..4].copy_from_slice(&40_000i32.to_le_bytes());
        lbytes[n * 4 + 4 * 4..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        ibytes[n * 4 + 4 * 4..][..4].copy_from_slice(&128i32.to_le_bytes());
        lbytes[n * 4 + 9 * 4..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        ibytes[n * 4 + 9 * 4..][..4].copy_from_slice(&300i32.to_le_bytes());
        let base = backend.arena().base_ptr();
        let null_stream = std::ptr::null_mut();
        rt.memcpy_htod_async(
            (base + logits_off as u64) as *mut std::ffi::c_void,
            lbytes.as_ptr().cast::<std::ffi::c_void>(),
            lbytes.len(),
            null_stream,
        )
        .unwrap();
        rt.memcpy_htod_async(
            (base + ids_off as u64) as *mut std::ffi::c_void,
            ibytes.as_ptr().cast::<std::ffi::c_void>(),
            ibytes.len(),
            null_stream,
        )
        .unwrap();

        // One steady-state closed loop: embed H2D -> 212-launch tape ->
        // 62 KiB/tok partial D2H -> on-host stage-2 reduce.
        fake_reset(&rt);
        let mallocs_before = rt.counters.malloc_count();
        let mut ctrl = StepControlSlot::default();
        ctrl.draft_window = 5;
        let embs: Vec<Vec<u16>> = (0..2).map(|t| vec![0x3F80u16 + t as u16; 2048]).collect();
        let refs: Vec<&[u16]> = embs.iter().map(|e| e.as_slice()).collect();
        let out = backend.execute_decode_step_with_embeddings(ctrl, &refs).unwrap();
        assert_eq!(out, vec![(40_000u32, 7.25f32), (128u32, 3.0f32)],
            "exact (token_id, max_logit) per sequence, lowest id on ties");

        // Traffic contract: embedding injection + MoE accumulator zero-fill
        // + control block H2D (the control block crosses last);
        // samples + logits partials + ids partials D2H.
        assert_eq!(
            fake_get(&rt, "htod"),
            3,
            "embed staging + MoE accumulator zeros + control block"
        );
        assert_eq!(fake_get(&rt, "last_htod_bytes"), 64, "control block crosses last");
        assert_eq!(fake_get(&rt, "dtoh"), 3, "samples + logits partials + ids partials");
        assert_eq!(
            fake_get(&rt, "last_dtoh_bytes"),
            (2 * n * 4) as i64,
            "only batch_tokens * n_chunks * 4 bytes per plane (~62 KiB/tok)"
        );
        assert_eq!(fake_get(&rt, "launch"), 208, "the r9700_fast 212-step tape dispatches");
        assert_eq!(fake_get(&rt, "device_sync"), 1);

        // Zero steady-state VRAM allocations: no hipMalloc, frozen counters
        // unchanged, and the step counted.
        assert_eq!(fake_get(&rt, "malloc"), 0, "steady state does 0 hipMalloc");
        assert_eq!(rt.counters.malloc_count(), mallocs_before);
        assert_eq!(backend.steps(), 1);
        drop(backend);
    }

    // -- Wave 14 Slice C: top-k down grid, grouped M=16 MoE, GDN conv1d,
    // QK-norm/RoPE/KV-store packing, decode-option selection, scratch budget.

    #[test]
    fn wmma_moe_down_grid_uses_top_k_8_slots() {
        // Regression: `ferrite_wmma_moe_w4nl_down_i8` launched [32, T, 1] and
        // left 7/8 of the routed slots un-down-projected. Top-k = 8 slots
        // per token, so the grid y extent must be T * 8 (the exact grid in
        // the ferrite-gpu-bench GPU-parity table).
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_w4nl_down_i8", 1), [32, 8, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_w4nl_down_i8", 4), [32, 32, 1]);
        // The trellis gate_up twin was always top-k scaled: same extents.
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_u4_i8", 1), [8, 8, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_u4_i8", 4), [8, 32, 1]);
    }

    /// Carve a standalone scratch + bindings pair for the Wave 14 packing
    /// tests (same seam as `wmma_pack_phase_args_matches_the_kernel_
    /// signatures`, with the GDN/QSA blocks filled in).
    fn wave14_scratch_bindings(t: usize) -> (ActivationScratchLayout, ModelWeightBindings) {
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(64 << 20);
        let scratch = ActivationScratchLayout::carve(&mut planner, &cfg, t).unwrap();
        let bindings = ModelWeightBindings {
            vram_base: 0x7F00_0000_0000,
            layers: vec![
                crate::layer_bindings::LayerWeightAddrs {
                    layer: 0,
                    hc_alpha: 0xA000,
                    norm_w: 0xA800,
                    attn_or_gdn_w: 0xB000,
                    router_w: 0xC000,
                    moe_gate_up_base: 0xD000,
                    moe_down_base: 0xE000,
                    shared_exp_w: 0xE800,
                    ple_proj_w: None,
                    gdn: Some(crate::layer_bindings::GdnAddrs {
                        ssm_inz: 0xB000,
                        ssm_ab: 0x1_1000,
                        ssm_conv1d: 0x1_2000,
                        ssm_a_log: 0x1_3000,
                        ssm_dt_bias: 0x1_4000,
                        ssm_norm: 0x1_5000,
                        ssm_out: 0x1_6000,
                    }),
                    qsa: Some(crate::layer_bindings::QsaAddrs {
                        attn_qg: 0xB000,
                        attn_k: 0x2_1000,
                        attn_v: 0x2_2000,
                        attn_output: 0x2_3000,
                        attn_q_norm: 0x2_4000,
                        attn_k_norm: 0x2_5000,
                        qsa_qk: 0x2_6000,
                        qsa_q_norm: 0x2_7000,
                        qsa_k_norm: 0x2_8000,
                    }),
                    ..Default::default()
                };
                40
            ],
            embed_tokens: 0xF000,
            lm_head: 0x1_0000,
            dflash_fc: 0,
            dflash_draft_head: 0,
            dflash_sel_proj: 0,
            dflash_layers: vec![],
            resolved_experts: 10_240,
            resolved_layers: 40,
            ..Default::default()
        };
        (scratch, bindings)
    }

    /// Pack one step and read the stored argument values back through the
    /// `kernelParams` pointer array (`kernelParams[i] = &arg`).
    fn pack_and_read(
        step: &KernelStep,
        batch_t: usize,
        control_dev: u64,
        arena_base: u64,
        scratch: &ActivationScratchLayout,
        bindings: &ModelWeightBindings,
    ) -> (Vec<u64>, Vec<u32>) {
        let mut args = KernelArgs::new();
        pack_phase_args(
            &mut args, step, batch_t, control_dev, 0x2000, arena_base, 0,
            Some(scratch), Some(bindings),
        );
        let n = args.count();
        let raw = args.as_param_ptrs();
        // Arg slots carry their natural size but not necessarily 8-byte
        // alignment (a u32 scalar lands at offset 4 mod 8 after a pointer);
        // HSA reads each param by its own type, so the test reads unaligned
        // too (debug builds check alignment strictly).
        let ptrs: Vec<u64> = (0..n).map(|i| unsafe { raw[i].cast::<u64>().read_unaligned() }).collect();
        let scalars: Vec<u32> = (0..n).map(|i| unsafe { raw[i].cast::<u32>().read_unaligned() }).collect();
        (ptrs, scalars)
    }

    #[test]
    fn grouped_m16_moe_arg_packing_and_grid_match_hip_signature() {
        // Exact 12-arg lists + grids of `ferrite_wmma_moe_grouped.hip`.
        let (scratch, bindings) = wave14_scratch_bindings(16);
        let base = 0x7F00_0000_0000u64;
        let p = |s: &ferrite_hal::arena::VramSlice| base + s.byte_offset as u64;

        // Grids: [inter_dim / 64, n_groups, 1] / [hidden / 64, n_groups, 1]
        // with n_groups = ceil(T * 8 / 16); block 128 for both.
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_grouped_m16", 16), [8, 8, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_grouped_m16", 4), [8, 2, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_trellis_grouped_m16", 1), [8, 1, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_w4nl_down_grouped_m16", 16), [32, 8, 1]);
        assert_eq!(kernel_grid_dims("ferrite_wmma_moe_w4nl_down_grouped_m16", 4), [32, 2, 1]);
        assert_eq!(kernel_block_threads("ferrite_wmma_moe_trellis_grouped_m16"), 128);
        assert_eq!(kernel_block_threads("ferrite_wmma_moe_w4nl_down_grouped_m16"), 128);

        // gate_up: x_i8, x_scales, trellis, row_scales, grp_exp_ids,
        // grp_counts, grp_tok_ids, grp_out_slots, out_i8, out_scales,
        // k_dim = 2048, inter_dim = 512.
        let gate_up = KernelStep {
            ordinal: 0,
            kernel: "ferrite_wmma_moe_trellis_grouped_m16",
            phase: PlanPhase::MoeGateUp,
            layer: Some(0),
        };
        let (ptrs, scalars) = pack_and_read(&gate_up, 16, 0x1000, base, &scratch, &bindings);
        assert_eq!(ptrs.len(), 12, "12 args per ferrite_wmma_moe_grouped.hip");
        assert_eq!(
            &ptrs[..10],
            &[
                p(&scratch.norm_i8),
                p(&scratch.norm_scales),
                0xD000, // trellis (moe_gate_up_base)
                0xD000, // row_scales (same relaid block)
                p(&scratch.grp_exp_ids),
                p(&scratch.grp_counts),
                p(&scratch.grp_tok_ids),
                p(&scratch.grp_out_slots),
                p(&scratch.moe_mid_i8),
                p(&scratch.moe_mid_scales),
            ]
        );
        assert_eq!((scalars[10], scalars[11]), (2048, 512), "k_dim, inter_dim");

        // down: mid_i8, mid_scales, w4_codes, w4_e4m3_sc, grp_exp_ids,
        // grp_counts, grp_in_slots, grp_tok_ids, grp_weights,
        // out_accum_f32, hidden_dim = 2048, inter_dim = 512.
        let down = KernelStep {
            ordinal: 1,
            kernel: "ferrite_wmma_moe_w4nl_down_grouped_m16",
            phase: PlanPhase::MoeDown,
            layer: Some(0),
        };
        let (ptrs, scalars) = pack_and_read(&down, 16, 0x1000, base, &scratch, &bindings);
        assert_eq!(ptrs.len(), 12, "12 args per ferrite_wmma_moe_grouped.hip");
        assert_eq!(
            &ptrs[..10],
            &[
                p(&scratch.moe_mid_i8),
                p(&scratch.moe_mid_scales),
                0xE000, // w4_codes (moe_down_base)
                0xE000, // w4_e4m3_sc (same relaid block)
                p(&scratch.grp_exp_ids),
                p(&scratch.grp_counts),
                p(&scratch.grp_in_slots),
                p(&scratch.grp_tok_ids),
                p(&scratch.grp_weights),
                p(&scratch.moe_accum_f32),
            ]
        );
        assert_eq!((scalars[10], scalars[11]), (2048, 512), "hidden_dim, inter_dim");

        // No layer bound: the placeholder quad, never a partial 12-pack.
        let no_layer = KernelStep { ordinal: 2, kernel: gate_up.kernel, phase: PlanPhase::MoeGateUp, layer: None };
        let mut args = KernelArgs::new();
        pack_phase_args(&mut args, &no_layer, 16, 0x1000, 0x2000, base, 0, Some(&scratch), Some(&bindings));
        assert_eq!(args.count(), 4);
    }

    #[test]
    fn gdn_conv1d_and_qknorm_rope_arg_packing_match_hip_signature() {
        let (scratch, bindings) = wave14_scratch_bindings(16);
        let base = 0x7F00_0000_0000u64;
        let p = |s: &ferrite_hal::arena::VramSlice| base + s.byte_offset as u64;

        // Grids: conv [ceil(6144 / 32), T, 1] block 32; qknorm [T, 18, 1]
        // block 256 (ferrite_gdn_conv_scan.hip / ferrite_qknorm_rope_kv.hip).
        assert_eq!(kernel_grid_dims("ferrite_gdn_conv1d_silu", 4), [192, 4, 1]);
        assert_eq!(kernel_block_threads("ferrite_gdn_conv1d_silu"), 32);
        assert_eq!(kernel_grid_dims("ferrite_qknorm_rope_kv_store_i8", 4), [4, 18, 1]);
        assert_eq!(kernel_grid_dims("ferrite_qknorm_rope_kv_store_i4r", 1), [1, 18, 1]);
        assert_eq!(kernel_block_threads("ferrite_qknorm_rope_kv_store_i8"), 256);
        // Tier 3A: the i4r attention read path — serial/multiseq run one
        // Wave32 per (head, token), the split-KV twin runs the 4-wave
        // block-128 contract like its i8 twin (exact launch table).
        assert_eq!(exact_kernel_block_threads("ferrite_attn_qsa_exact_i4r"), 32);
        assert_eq!(exact_kernel_block_threads("ferrite_attn_qsa_exact_i4r_multiseq"), 32);
        assert_eq!(exact_kernel_block_threads("ferrite_w79c_attn_qsa_exact_i4r_splitkv4"), 128);

        // ferrite_gdn_conv1d_silu: ctrl, x_ring, w_bf16, bias, out_bf16,
        // n_channels = 6144, max_spec = 7 — 7 args.
        let conv = KernelStep {
            ordinal: 0,
            kernel: "ferrite_gdn_conv1d_silu",
            phase: PlanPhase::GdnRecurrent,
            layer: Some(0),
        };
        let (ptrs, scalars) = pack_and_read(&conv, 16, 0x1000, base, &scratch, &bindings);
        assert_eq!(ptrs.len(), 7, "7 args per ferrite_gdn_conv_scan.hip");
        assert_eq!(
            &ptrs[..5],
            &[
                0x1000, // ctrl
                p(&scratch.gdn_conv_ring),
                0x1_2000, // ssm_conv1d
                p(&scratch.gdn_conv_bias), // Wave 19: dedicated zeroed bias plane
                p(&scratch.gdn_conv_out),
            ]
        );
        assert_eq!((scalars[5], scalars[6]), (6144, 7), "n_channels, max_spec");

        // ferrite_qknorm_rope_kv_store_i8 / _i4r: 17 args, identical packing.
        for name in ["ferrite_qknorm_rope_kv_store_i8", "ferrite_qknorm_rope_kv_store_i4r"] {
            let qknorm = KernelStep {
                ordinal: 1,
                kernel: name,
                phase: PlanPhase::QsaAttention,
                layer: Some(0),
            };
            let (ptrs, scalars) = pack_and_read(&qknorm, 16, 0x1000, base, &scratch, &bindings);
            assert_eq!(ptrs.len(), 17, "{name}: 17 args per ferrite_qknorm_rope_kv.hip");
            let seg = (16 * 16 * 256 * 2) as u64; // qkv segment stride at T = 16
            let qkv = p(&scratch.qkv_bf16);
            assert_eq!(
                &ptrs[..14],
                &[
                    qkv,          // q_bf16
                    qkv + 2 * seg, // k_bf16 (k segment)
                    qkv + 3 * seg, // v_bf16 (v segment)
                    0x2_4000,     // q_w_bf16 = attn_q_norm
                    0x2_5000,     // k_w_bf16 = attn_k_norm
                    p(&scratch.qsa_rope_cos),
                    p(&scratch.qsa_rope_sin),
                    p(&scratch.qsa_positions),
                    qkv,          // q_out_bf16 (in place)
                    p(&scratch.qsa_k_pages),
                    p(&scratch.qsa_k_scales),
                    p(&scratch.qsa_v_pages),
                    p(&scratch.qsa_v_scales),
                    p(&scratch.qsa_slot_to_page),
                ],
                "{name}: pointer args"
            );
            let eps = unsafe {
                let mut a = KernelArgs::new();
                pack_phase_args(
                    &mut a, &qknorm, 16, 0x1000, 0x2000, base, 0, Some(&scratch), Some(&bindings),
                );
                let ps = a.as_param_ptrs();
                *(ps[14].cast::<f32>())
            };
            assert_eq!(eps, 1e-5f32, "{name}: eps");
            assert_eq!((scalars[15], scalars[16]), (16, 2), "{name}: n_q_heads, n_kv_heads");
        }

        // GDN conv on a QSA layer (no GDN block) and qknorm on a GDN layer
        // (no QSA block) both fall back to the placeholder quad.
        let conv_on_qsa = KernelStep {
            ordinal: 2,
            kernel: "ferrite_gdn_conv1d_silu",
            phase: PlanPhase::GdnRecurrent,
            layer: None,
        };
        let mut args = KernelArgs::new();
        pack_phase_args(&mut args, &conv_on_qsa, 16, 0x1000, 0x2000, base, 0, Some(&scratch), Some(&bindings));
        assert_eq!(args.count(), 4, "no layer: placeholder quad");
    }

    #[test]
    fn select_decode_options_switches_to_grouped_m16_at_batch_4() {
        // T = 1..3: the per-slot Wave 6/7 pair (r9700_fast).
        for t in 0..4usize {
            let opts = select_decode_options(t);
            assert!(!opts.use_grouped_m16_moe, "T = {t} stays per-slot");
            assert!(opts.use_wmma_moe && opts.use_w4_lm_head);
            assert!(!opts.use_fp8_trunk_wmma, "T = {t} < 16 keeps the scalar trunk");
        }
        // T >= 4: the M=16 grouped pair.
        for t in [4usize, 8, 16, 64] {
            let opts = select_decode_options(t);
            assert!(opts.use_grouped_m16_moe, "T = {t} groups");
            assert!(opts.use_wmma_moe && opts.use_w4_lm_head);
            assert_eq!(opts.use_fp8_trunk_wmma, t >= 16, "FP8 trunk band unchanged");
        }
        // The selection compiles the grouped tape end to end.
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = crate::forward_plan::DecodeGraphPlan::compile_with_options(
            &cfg,
            select_decode_options(4),
        );
        assert_eq!(plan.counts.total_launches, 212);
        assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_grouped_m16"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_u4_i8"));
    }

    #[test]
    fn activation_scratch_with_grouped_descriptors_stays_under_64_mib() {
        // Worst-case startup batch (the sampled-token capacity, 64 rows):
        // the 31-plane layout with the grouped descriptors, GDN conv ring
        // and QSA KV/RoPE planes must stay well under 64 MiB.
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(64 * 1024 * 1024);
        let layout = ActivationScratchLayout::carve(&mut planner, &cfg, 64).expect("carve fits 64 MiB");
        assert!(
            layout.total_bytes() <= 64 * 1024 * 1024,
            "scratch total {} B exceeds 64 MiB",
            layout.total_bytes()
        );
        // Descriptor capacity: worst case max_groups = 64 * 8 = 512 groups
        // x 16 slots.
        assert_eq!(layout.grp_exp_ids.byte_len, 512 * 4);
        assert_eq!(layout.grp_counts.byte_len, 512 * 4);
        assert_eq!(layout.grp_tok_ids.byte_len, 512 * 16 * 4);
        assert_eq!(layout.grp_out_slots.byte_len, 512 * 16 * 4);
        assert_eq!(layout.grp_in_slots.byte_len, 512 * 16 * 4);
        assert_eq!(layout.grp_weights.byte_len, 512 * 16 * 4);
        // GDN conv ring: 10 rows x 6144 channels x BF16.
        assert_eq!(layout.gdn_conv_ring.byte_len, 10 * 6144 * 2);
        assert_eq!(layout.gdn_conv_out.byte_len, 64 * 6144 * 2);
        // QSA pools: 64 pages x 2 KV heads x 4 slots x 256.
        assert_eq!(layout.qsa_k_pages.byte_len, 64 * 2 * 4 * 256);
        assert_eq!(layout.qsa_v_pages.byte_len, 64 * 2 * 4 * 256);
    }

    // -- Wave 15 Slice A: HIP Graph capture/replay in execute_step ----------

    #[test]
    fn hip_graph_captures_on_step_one_and_replays_on_step_two() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let mut backend = fake_backend(&rt);
        assert!(!backend.hip_graph_enabled(), "graphs stay off by default");
        backend.set_hip_graph_enabled(true);
        assert!(backend.hip_graph_enabled());
        assert_eq!(backend.hip_graph_count(), 0);
        assert_eq!(backend.hip_graph_replays(), 0);

        let plan = pinned_plan();
        assert_eq!(plan.counts.total_launches, 212);
        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];

        // Step 1: capture the 208-launch chain (one begin/end capture, one
        // instantiate), then run it once through ONE hipGraphLaunch.
        fake_reset(&rt);
        let tokens = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens.len(), 2);
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "step 1 begins capture");
        assert_eq!(fake_get(&rt, "end_capture"), 1, "step 1 ends capture");
        assert_eq!(fake_get(&rt, "instantiate"), 1, "step 1 instantiates");
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "step 1 runs the graph once");
        assert_eq!(backend.hip_graph_count(), 1, "one cached graph per batch width");
        assert_eq!(backend.hip_graph_replays(), 0, "step 1 is not a replay");
        // The captured chain still enqueues every GPU launch (the fake shim
        // records them inside the capture window).
        assert_eq!(fake_get(&rt, "launch"), 208, "the 208 GPU launches are captured");
        // The AQL tape recorded the same 208 packets on step 1.
        assert_eq!(backend.tape_len(2), 208);

        // Step 2 (same batch_t): pure replay — 0 hipModuleLaunchKernel,
        // 1 hipGraphLaunch, no recapture.
        fake_reset(&rt);
        let tokens2 = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens2.len(), 2);
        assert_eq!(fake_get(&rt, "launch"), 0, "replay dispatches no kernel launches");
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "replay is ONE hipGraphLaunch");
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "no recapture on replay");
        assert_eq!(fake_get(&rt, "end_capture"), 0);
        assert_eq!(fake_get(&rt, "instantiate"), 0);
        assert_eq!(backend.hip_graph_replays(), 1, "one replay counted");
        assert_eq!(backend.hip_graph_count(), 1, "the cached graph is reused");
        // The control block + PLE H2D still cross per step (outside the graph).
        assert_eq!(fake_get(&rt, "htod"), 2, "control + PLE H2D stay per-step");

        // A third batch width captures its own graph (per-batch-width cache).
        let batch7 = decode_batch(7);
        fake_reset(&rt);
        backend.execute_step(&batch7, &plan, &ple).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1);
        assert_eq!(fake_get(&rt, "instantiate"), 1);
        assert_eq!(backend.hip_graph_count(), 2, "one graph per batch width");
        drop(backend);
    }

    #[test]
    fn hip_graph_fail_stop_marks_cached_graphs_faulted() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let mut backend = fake_backend(&rt);
        backend.set_hip_graph_enabled(true);
        let plan = pinned_plan();
        let batch = decode_batch(2);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        // Step 1 captures + instantiates + caches one graph executable.
        backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(backend.hip_graph_count(), 1);

        // Fail-stop: the failed hipDeviceSynchronize marks every cached
        // graph executable faulted, so the backend drop skips
        // hipGraphExecDestroy.
        fake_reset(&rt);
        fake_fail_sync(&rt);
        let err = backend.execute_step(&batch, &plan, &ple);
        assert!(
            matches!(err, Err(EngineError::Hal(ferrite_hal::HalError::Hip { op: "hipDeviceSynchronize", .. }))),
            "sync failure surfaces as EngineError::Hal, got {err:?}"
        );
        drop(backend);
        assert_eq!(fake_get(&rt, "graph_exec_destroy"), 0, "faulted graph skips exec destroy");
    }

    /// Wave 32B Part 3 + Wave 33A: the exact-trunk HIP Graph
    /// capture/replay on the fake shim. Capture is DEFERRED to the
    /// SECOND call per `(batch_tokens, batch_seqs, seq_slot, spec)` key:
    /// the first call runs the plain tape (one-shot prefill chunks never
    /// pay the capture penalty), the second call captures the WHOLE trunk
    /// into ONE executable (Wave 53A D1: one begin/end capture +
    /// instantiate pair) and runs the step through it; every later call
    /// is a pure replay (no recapture, ONE hipGraphLaunch).
    /// `set_exact_hip_graph(false)` — the `FERRITE_NO_HIP_GRAPH=1` opt-out —
    /// falls back to plain per-step dispatch. The live bit-exactness vs
    /// the uncaptured path rides the coordinator's full-VRAM ferrited runs
    /// (the 21 GiB one-shot needs the maintenance window).
    #[test]
    fn exact_trunk_hip_graph_captures_and_replays() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let t = 4usize;
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        assert!(backend.exact_hip_graph(), "the exact-trunk graphs default ON");
        assert_eq!(backend.exact_graph_count(), 0);
        assert_eq!(backend.exact_hip_graph_replays(), 0);

        // Deterministic bf16 embedding rows + token ids.
        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs: Vec<&[u16]> = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];

        // Step 1 (the key's FIRST call): plain dispatch, NO capture —
        // the Wave 33A deferred-capture contract (one-shot prefill
        // chunks stay off the ~47 ms capture path).
        fake_reset(&rt);
        let tokens1 = backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                0,
                None,
            )
            .unwrap();
        assert_eq!(tokens1.len(), t);
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "first call does not capture");
        assert_eq!(fake_get(&rt, "end_capture"), 0);
        assert_eq!(fake_get(&rt, "instantiate"), 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 0, "first call replays no graph");
        assert!(fake_get(&rt, "launch") > 0, "the first call runs the plain tape");
        assert_eq!(backend.exact_graph_count(), 0, "nothing cached yet");
        assert_eq!(backend.exact_hip_graph_replays(), 0);

        // Step 2 (the key's SECOND call): capture the WHOLE trunk into
        // ONE graph (Wave 53A D1), then run the step through it.
        fake_reset(&rt);
        let tokens2 = backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                t,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "the whole trunk captures once");
        assert_eq!(fake_get(&rt, "end_capture"), 1);
        assert_eq!(fake_get(&rt, "instantiate"), 1);
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "ONE whole-trunk graph runs the step");
        assert_eq!(backend.exact_graph_count(), 1, "one cached graph per key");
        assert!(fake_get(&rt, "launch") > 0, "the captured chains enqueue every launch");

        // Step 3: pure replay — no recapture, the same ONE graph launch.
        fake_reset(&rt);
        let tokens3 = backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                2 * t,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "no recapture on replay");
        assert_eq!(fake_get(&rt, "end_capture"), 0);
        assert_eq!(fake_get(&rt, "instantiate"), 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "launch"), 0, "replay dispatches no kernel launches");
        assert_eq!(backend.exact_hip_graph_replays(), 2);
        assert_eq!(backend.exact_graph_count(), 1);
        assert_eq!(tokens2, tokens3, "the fake readback is deterministic");

        // The FERRITE_NO_HIP_GRAPH=1 opt-out: plain dispatch, no graph launches.
        backend.set_exact_hip_graph(false);
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                3 * t,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "graph_launch"), 0, "opt-out dispatches no graphs");
        assert!(fake_get(&rt, "launch") > 0, "opt-out dispatches the plain tape");
        assert_eq!(backend.exact_hip_graph_replays(), 2, "the counter freezes");
        drop(backend);
    }

    /// Wave 58A D1: the spec-restore HIP Graph capture/replay on the fake
    /// shim. The first call per `(c_seqs, block_len)` key runs the eager
    /// burst; the SECOND call captures the three ctrl-slot restore twins
    /// into ONE graph (deferred capture, the Wave 33A contract) and runs
    /// the restore through it; every later call is a pure replay (no
    /// recapture, ONE hipGraphLaunch, the pinned n_commits H2D outside
    /// the graph). `set_spec_restore_graph(false)` — the
    /// `FERRITE_NO_SPEC_GRAPH=1` opt-out — falls back to the eager burst.
    #[test]
    fn spec_restore_graph_captures_and_replays() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        assert!(backend.spec_restore_graph_enabled());

        // Call 1 (the key's FIRST call): the eager burst, NO capture.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert_eq!(
            fake_get(&rt, "begin_capture"),
            0,
            "first call does not capture"
        );
        assert_eq!(fake_get(&rt, "graph_launch"), 0);
        assert!(fake_get(&rt, "launch") > 0, "the eager burst launches");
        assert_eq!(backend.spec_restore_captures(), 0);
        assert_eq!(backend.spec_restore_replays(), 0);

        // Call 2 (the key's SECOND call): capture the THREE ctrl-slot
        // restore twins into ONE graph, then run the restore through it.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert_eq!(
            fake_get(&rt, "begin_capture"),
            1,
            "the restore captures once"
        );
        assert_eq!(fake_get(&rt, "end_capture"), 1);
        assert_eq!(fake_get(&rt, "instantiate"), 1);
        assert_eq!(
            fake_get(&rt, "graph_launch"),
            1,
            "ONE graph runs the restore"
        );
        assert_eq!(
            fake_get(&rt, "launch"),
            3,
            "the three restore twins capture"
        );
        assert_eq!(
            fake_get(&rt, "htod"),
            1,
            "the pinned n_commits H2D stays outside"
        );
        assert_eq!(backend.spec_restore_captures(), 1);
        assert_eq!(backend.spec_restore_replays(), 1);

        // Call 3: pure replay — no recapture, the same ONE graph launch.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[5], 8).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "no recapture on replay");
        assert_eq!(
            fake_get(&rt, "launch"),
            0,
            "replay dispatches no kernel launches"
        );
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "htod"), 1, "the ctrl H2D rides every replay");
        assert_eq!(backend.spec_restore_replays(), 2);
        assert_eq!(backend.spec_restore_captures(), 1);

        // A DIFFERENT block_len is a different key: its first call is
        // eager again (the graph structure is per-key).
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[2], 4).unwrap();
        assert_eq!(fake_get(&rt, "graph_launch"), 0, "a fresh key starts eager");
        assert!(fake_get(&rt, "launch") > 0);
        assert_eq!(backend.spec_restore_replays(), 2, "the counter freezes");

        // The FERRITE_NO_SPEC_GRAPH=1 opt-out: eager burst, frozen counters.
        backend.set_spec_restore_graph(false);
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert_eq!(
            fake_get(&rt, "graph_launch"),
            0,
            "opt-out dispatches no graphs"
        );
        assert!(
            fake_get(&rt, "launch") > 0,
            "opt-out dispatches the eager burst"
        );
        assert_eq!(backend.spec_restore_replays(), 2);
        drop(backend);
    }

    /// Wave 33A fix 1: [`ExactGraphKey`] distinguishes `seq_slot`, and a
    /// chain prefill (one one-shot call per seq_slot 0..C-1) NEVER
    /// captures or replays — each slot's key is seen exactly once, so
    /// seq 1..C-1 cannot replay seq 0's graph, and no key pays the
    /// capture penalty during prefill. A repeat of seq_slot 0 (the
    /// second call of ITS key) is the first capture.
    #[test]
    fn exact_graph_key_distinguishes_seq_slot() {
        // The key contract itself: same batch geometry, different slot.
        let k0: ExactGraphKey = (8, 1, 0, false, true, 0, true, false, true, false);
        let k1: ExactGraphKey = (8, 1, 1, false, true, 0, true, false, true, false);
        let k_kv: ExactGraphKey = (8, 1, 0, false, true, 0, false, true, true, false);
        let k_full: ExactGraphKey = (8, 1, 0, false, true, 0, false, false, true, false);
        let k_greedy: ExactGraphKey = (8, 1, 0, false, true, 0, true, false, false, false);
        let k_screened: ExactGraphKey = (8, 1, 0, false, true, 0, true, false, true, true);
        assert_ne!(k0, k1, "seq_slot 0 and 1 are different graph keys");
        assert_ne!(k_kv, k_full, "kv_only_last_layer must distinguish graph keys");
        assert_ne!(k0, k_greedy, "lm_topk_gpu must distinguish graph keys");
        assert_ne!(k0, k_screened, "lm_head_screened must distinguish graph keys");
        assert_ne!(
            (8, 1, 0, false, true),
            (8, 1, 0, true, true),
            "the spec tape is a different graph key"
        );
        assert_ne!(
            (8, 1, 0, true, true),
            (8, 1, 0, true, false),
            "Wave 41C: the prefill-capture and anchor-replay spec tapes are different keys"
        );

        // The behavioural leg on the fake shim: a 4-slot chain carve.
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let t = 8usize;
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            4,
            &upload,
            None,
        )
        .expect("fake 4-slot exact backend must build");
        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs: Vec<&[u16]> = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];

        // Chain prefill: one one-shot call per seq_slot, 0..3.
        for slot in 0..4u32 {
            backend.set_seq_slot(slot).expect("slot in the carved range");
            fake_reset(&rt);
            backend
                .execute_exact_trunk_step_with_embeddings(
                    StepControlSlot::default(),
                    &refs,
                    &ids,
                    0,
                    None,
                )
                .unwrap();
            assert_eq!(
                fake_get(&rt, "begin_capture"),
                0,
                "one-shot prefill seq_slot {slot} never captures"
            );
            assert_eq!(fake_get(&rt, "graph_launch"), 0, "seq_slot {slot} replays no graph");
            assert!(fake_get(&rt, "launch") > 0, "seq_slot {slot} runs the plain tape");
        }
        assert_eq!(backend.exact_graph_count(), 0, "prefill caches no graphs");
        assert_eq!(backend.exact_hip_graph_replays(), 0);

        // The SECOND call of seq_slot 0's key captures seq_slot 0's OWN
        // graph; a third call replays it. seq_slot 1 then needs its OWN
        // second call to capture its own graph — with the old
        // `(batch_tokens, batch_seqs, cpu_seam)` key, seq 1's FIRST call
        // would already have replayed seq 0's graph (the c=4 divergence).
        backend.set_seq_slot(0).expect("slot 0");
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                0,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "seq_slot 0's second call captures");
        assert_eq!(backend.exact_graph_count(), 1);
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                0,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "the third call replays");
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "seq_slot 0 replays its own graph");

        // seq_slot 1's prefill call was its FIRST seen; this second call
        // captures seq_slot 1's OWN graph (a distinct key — with the old
        // `(batch_tokens, batch_seqs, cpu_seam)` key this very call would
        // have been seq_slot 0's replay partner, replaying seq 0's state
        // pointers instead of its own).
        backend.set_seq_slot(1).expect("slot 1");
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                0,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "seq_slot 1 captures its own graph");
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "and replays it in the same call");
        assert_eq!(backend.exact_graph_count(), 2, "one cached whole-trunk graph per seq_slot");
        // The third call of seq_slot 1's key: a pure replay, no recapture.
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs,
                &ids,
                0,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "the third call replays");
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "seq_slot 1 replays its own graph");
        assert_eq!(fake_get(&rt, "launch"), 0, "replay dispatches no kernel launches");
        drop(backend);
    }

    // -- Wave 16 Slice A: the full 40-layer trunk graph on the fake shim --

    /// Scratch + bindings with the COMPLETE Wave 16 trunk plane set: the
    /// 8 HC planes, the 3 shared-expert planes, the GDN/QSA blocks and the
    /// global output HC planes (all non-zero, distinct).
    fn wave16_scratch_bindings(t: usize) -> (ActivationScratchLayout, ModelWeightBindings) {
        let (mut scratch, mut bindings) = wave14_scratch_bindings(t);
        let _ = &mut scratch;
        for l in bindings.layers.iter_mut() {
            l.hc.attn_hc_down = 0x30_000;
            l.hc.attn_hc_inject = 0xA000;
            l.hc.attn_hc_norm = 0xA800;
            l.hc.attn_hc_up = 0x31_000;
            l.hc.ffn_hc_down = 0x32_000;
            l.hc.ffn_hc_inject = 0x33_000;
            l.hc.ffn_hc_norm = 0x34_000;
            l.hc.ffn_hc_up = 0x35_000;
            l.ffn_down_shexp = 0x36_000;
            l.ffn_gate_shexp = 0x37_000;
        }
        bindings.output_hc_norm = 0x38_000;
        bindings.output_hc_up = 0x39_000;
        bindings.output_hc_down = 0x3A_000;
        (scratch, bindings)
    }

    /// The exact `.hip` signature arg count for one full-trunk GPU step
    /// (Wave 18: parsed live from the `.hip` sources — no hand-maintained
    /// table can drift again).
    fn expected_trunk_arg_count(step: &KernelStep) -> usize {
        *hip_param_counts()
            .get(manifest_kernel_name(step.kernel))
            .unwrap_or_else(|| panic!("{}: no .hip signature parsed", step.kernel))
    }

    #[test]
    fn full_trunk_every_gpu_step_packs_real_bound_addresses_and_exact_args() {
        let t = 4; // select_decode_options(4): the grouped M=16 pair
        let (scratch, bindings) = wave16_scratch_bindings(t);
        let base = 0x7F00_0000_0000u64;
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_full_trunk(&cfg, select_decode_options(t));
        assert_eq!(plan.steps.len(), 533);
        let host_phases = [
            PlanPhase::PlePrefetch,
            PlanPhase::PleInjectH2d,
            PlanPhase::DflashContext,
            PlanPhase::DflashQuery,
        ];
        let mut weight_slots = 0;
        for step in plan.steps.iter().filter(|s| !host_phases.contains(&s.phase)) {
            let (ptrs, _scalars) = pack_and_read(step, t, 0x1000, base, &scratch, &bindings);
            assert_eq!(
                ptrs.len(),
                expected_trunk_arg_count(step),
                "layer {:?} phase {:?}",
                step.layer,
                step.phase
            );
            // Zero placeholder fallbacks: every trunk phase packs beyond
            // the 4-arg quad and its bound weight pointers are non-zero.
            if !matches!(
                step.phase,
                PlanPhase::DflashTapGather | PlanPhase::DflashCoupleVerify | PlanPhase::StepAdvance
            ) {
                assert!(
                    ptrs.len() > 4 || matches!(step.phase, PlanPhase::HcWriteAttn | PlanPhase::HcWriteFfn),
                    "phase {:?} fell back to the placeholder quad",
                    step.phase
                );
                match step.phase {
                    PlanPhase::GdnInProj => {
                        assert_eq!(ptrs[2], 0xB000, "ssm_inz bound");
                        weight_slots += 1;
                    }
                    PlanPhase::GdnOutProj => {
                        assert_eq!(ptrs[2], 0x1_6000, "ssm_out bound");
                        weight_slots += 1;
                    }
                    PlanPhase::QsaQkvProj => {
                        assert_eq!(ptrs[2], 0xB000, "attn_qg bound");
                        weight_slots += 1;
                    }
                    PlanPhase::QsaOutProj => {
                        assert_eq!(ptrs[2], 0x2_3000, "attn_output bound");
                        weight_slots += 1;
                    }
                    PlanPhase::HcWriteAttn => {
                        assert_eq!(ptrs[2], 0x31_000, "attn_hc_up bound");
                        weight_slots += 1;
                    }
                    PlanPhase::HcWriteFfn => {
                        assert_eq!(ptrs[3], 0x35_000, "ffn_hc_up bound");
                        weight_slots += 1;
                    }
                    PlanPhase::HcReadFfn => {
                        assert_eq!(ptrs[1], 0x33_000, "ffn_hc_inject bound");
                        weight_slots += 1;
                    }
                    PlanPhase::SharedExpGateUp => {
                        assert_eq!(ptrs[2], 0xE800, "shared_exp_w bound");
                        assert_eq!(ptrs[4], 0x37_000, "ffn_gate_shexp bound");
                        weight_slots += 2;
                    }
                    PlanPhase::SharedExpDown => {
                        assert_eq!(ptrs[1], 0x36_000, "ffn_down_shexp bound");
                        weight_slots += 1;
                    }
                    PlanPhase::FinalNorm => {
                        assert_eq!(ptrs[1], 0x39_000, "output_hc_up bound");
                        weight_slots += 1;
                    }
                    PlanPhase::LmHead => {
                        assert_eq!(ptrs[2], 0x1_0000, "output.weight bound");
                        weight_slots += 1;
                    }
                    PlanPhase::Router => {
                        assert_eq!(ptrs[1], 0xC000, "router_w bound");
                        weight_slots += 1;
                    }
                    PlanPhase::MoeGateUp => {
                        assert_eq!(ptrs[2], 0xD000, "moe_gate_up_base bound");
                        weight_slots += 1;
                    }
                    PlanPhase::MoeDown => {
                        assert_eq!(ptrs[2], 0xE000, "moe_down_base bound");
                        weight_slots += 1;
                    }
                    _ => {}
                }
                // No trunk phase may pack a zero device pointer.
                for (i, p) in ptrs.iter().enumerate() {
                    assert_ne!(*p, 0, "layer {:?} phase {:?} arg {i}: zero pointer", step.layer, step.phase);
                }
            }
        }
        // Weight-bound steps: 60 GDN dense projs + 20 QSA dense projs +
        // 80 HC writes + 40 FFN HC reads + 80 shared-expert weight slots
        // (2 each) + 40 shared-expert downs + 40 routers + 80 MoE +
        // FinalNorm + LmHead = 442 on the 533-step tape.
        assert_eq!(weight_slots, 60 + 20 + 80 + 40 + 80 + 40 + 40 + 80 + 1 + 1);
    }

    #[test]
    fn full_trunk_executes_with_exact_grids_blocks_and_zero_alloc() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let t = 4;
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            t,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");
        let plan = DecodeGraphPlan::compile_full_trunk(&cfg, select_decode_options(t));
        assert_eq!(plan.counts.total_launches, 533);
        let gpu_steps: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| {
                !matches!(
                    s.phase,
                    PlanPhase::PlePrefetch | PlanPhase::PleInjectH2d | PlanPhase::DflashContext
                        | PlanPhase::DflashQuery
                )
            })
            .collect();
        assert_eq!(gpu_steps.len(), 529, "533 steps minus 4 host/H2D steps");

        let batch = decode_batch(t);
        let ple = vec![0.01f32; PLE_INJECT_WORDS];
        fake_reset(&rt);
        let tokens = backend.execute_step(&batch, &plan, &ple).unwrap();
        assert_eq!(tokens.len(), t);
        assert_eq!(fake_get(&rt, "launch"), 529, "every GPU step dispatches");
        assert_eq!(fake_get(&rt, "malloc"), 0, "steady state does 0 hipMalloc");
        assert_eq!(fake_get(&rt, "device_sync"), 1);

        // Exact grid/block per recorded AQL packet (grid_size_* = grid *
        // block, workgroup_size_x = block).
        let tape = backend.tape(t).expect("tape recorded");
        assert_eq!(tape.packets.len(), 529);
        for (step, pkt) in gpu_steps.iter().zip(tape.packets.iter()) {
            let block = kernel_block_threads(manifest_kernel_name(step.kernel));
            assert_eq!(pkt.workgroup_size_x as usize, block as usize, "{:?}", step.phase);
            let (gx, gy) = match step.phase {
                PlanPhase::HcRead | PlanPhase::HcReadFfn | PlanPhase::FinalNorm => {
                    (t as u32 * 512, 1)
                }
                // Wave 44A: the router re-bodies at block 1024 ->
                // grid_size_x = t * 1024.
                PlanPhase::Router => (t as u32 * 1024, 1),
                PlanPhase::GdnInProj => (768 * 256, t as u32),
                PlanPhase::GdnConv1d => (192 * 32, t as u32),
                // Wave 18: GDN recurrent grid [128, 32, 1] block 32.
                PlanPhase::GdnRecurrent => (128 * 32, 32),
                PlanPhase::GdnOutProj | PlanPhase::QsaOutProj | PlanPhase::SharedExpDown => {
                    (256 * 256, t as u32)
                }
                PlanPhase::QsaQkvProj => (1024 * 256, t as u32),
                PlanPhase::QsaQkNormRopeKv => (t as u32 * 256, 18),
                // Wave 18: QSA decode grid [16, T, 1] block 128.
                PlanPhase::QsaAttention => (16 * 128, t as u32),
                PlanPhase::HcWriteAttn | PlanPhase::HcWriteFfn => (16 * 32, t as u32),
                PlanPhase::MoeGateUp => (8 * 128, 2), // grouped: ceil(4*8/16) = 2 groups
                PlanPhase::MoeDown => (32 * 128, 2),
                PlanPhase::SharedExpGateUp => (4 * 256, t as u32),
                PlanPhase::LmHead => (7_753 * 256, t as u32),
                // Wave 18: verify + advance are single-block; the tap
                // gather is a flat ceil(T * hidden / 256) x 256 copy.
                PlanPhase::StepAdvance => (1 * 32, 1),
                PlanPhase::DflashTapGather => (t as u32 * 2048, 1),
                PlanPhase::DflashCoupleVerify => (1 * 32, 1),
                other => panic!("unexpected GPU phase {other:?}"),
            };
            assert_eq!(pkt.grid_size_x, gx, "grid x for {:?}", step.phase);
            assert_eq!(pkt.grid_size_y, gy, "grid y for {:?}", step.phase);
        }
        // Phase coverage: every trunk phase present at its exact count.
        for (phase, n) in [
            (PlanPhase::HcRead, 40),
            (PlanPhase::GdnInProj, 30),
            (PlanPhase::GdnConv1d, 30),
            (PlanPhase::GdnRecurrent, 30),
            (PlanPhase::GdnOutProj, 30),
            (PlanPhase::QsaQkvProj, 10),
            (PlanPhase::QsaQkNormRopeKv, 10),
            (PlanPhase::QsaAttention, 10),
            (PlanPhase::QsaOutProj, 10),
            (PlanPhase::HcWriteAttn, 40),
            (PlanPhase::HcReadFfn, 40),
            (PlanPhase::Router, 40),
            (PlanPhase::MoeGateUp, 40),
            (PlanPhase::MoeDown, 40),
            (PlanPhase::SharedExpGateUp, 40),
            (PlanPhase::SharedExpDown, 40),
            (PlanPhase::HcWriteFfn, 40),
            (PlanPhase::FinalNorm, 1),
            (PlanPhase::LmHead, 1),
            (PlanPhase::DflashTapGather, 5),
            (PlanPhase::DflashCoupleVerify, 1),
            (PlanPhase::StepAdvance, 1),
        ] {
            let c = gpu_steps.iter().filter(|s| s.phase == phase).count();
            assert_eq!(c, n, "{phase:?} dispatch count");
        }
        drop(backend);
    }

    #[test]
    fn execute_full_trunk_step_with_embeddings_closes_the_loop() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let plan_weights = synthetic_w5_plan();
        let n = cfg.vocab_size.div_ceil(32); // 7,753 chunks
        let mut backend = Gfx1201LiveBackend::new_with_bindings(
            rt.clone(),
            kernels,
            16 * 1024 * 1024,
            &cfg,
            2,
            &plan_weights,
            None,
        )
        .expect("backend with bindings must build");
        // Seed the fake device LM head partial planes: token 0 wins at id
        // 40,000 (chunk 1250, logit 7.25); token 1 ties at 3.0 between
        // ids 128 and 300 — the lowest id must win.
        let (logits_off, ids_off) = {
            let s = backend.scratch().as_ref().unwrap();
            (s.lm_head_logits.byte_offset, s.lm_head_ids.byte_offset)
        };
        let mut lbytes = vec![0u8; 2 * n * 4];
        let mut ibytes = vec![0u8; 2 * n * 4];
        for t in 0..2usize {
            for c in 0..n {
                ibytes[t * n * 4 + c * 4..][..4].copy_from_slice(&((c as i32) * 32).to_le_bytes());
            }
        }
        lbytes[1250 * 4..][..4].copy_from_slice(&7.25f32.to_le_bytes());
        ibytes[1250 * 4..][..4].copy_from_slice(&40_000i32.to_le_bytes());
        lbytes[n * 4 + 4 * 4..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        ibytes[n * 4 + 4 * 4..][..4].copy_from_slice(&128i32.to_le_bytes());
        lbytes[n * 4 + 9 * 4..][..4].copy_from_slice(&3.0f32.to_le_bytes());
        ibytes[n * 4 + 9 * 4..][..4].copy_from_slice(&300i32.to_le_bytes());
        let base = backend.arena().base_ptr();
        let null_stream = std::ptr::null_mut();
        rt.memcpy_htod_async(
            (base + logits_off as u64) as *mut std::ffi::c_void,
            lbytes.as_ptr().cast::<std::ffi::c_void>(),
            lbytes.len(),
            null_stream,
        )
        .unwrap();
        rt.memcpy_htod_async(
            (base + ids_off as u64) as *mut std::ffi::c_void,
            ibytes.as_ptr().cast::<std::ffi::c_void>(),
            ibytes.len(),
            null_stream,
        )
        .unwrap();

        fake_reset(&rt);
        let mallocs_before = rt.counters.malloc_count();
        let mut ctrl = StepControlSlot::default();
        ctrl.draft_window = 5;
        let embs: Vec<Vec<u16>> = (0..2).map(|t| vec![0x3F80u16 + t as u16; 2048]).collect();
        let refs: Vec<&[u16]> = embs.iter().map(|e| e.as_slice()).collect();
        let out = backend.execute_full_trunk_step_with_embeddings(ctrl, &refs).unwrap();
        assert_eq!(out, vec![(40_000u32, 7.25f32), (128u32, 3.0f32)]);
        // The full-trunk tape (533 steps, 529 GPU launches) dispatches with
        // zero steady-state allocations.
        assert_eq!(fake_get(&rt, "launch"), 529, "the full-trunk tape dispatches");
        assert_eq!(fake_get(&rt, "device_sync"), 1);
        assert_eq!(fake_get(&rt, "malloc"), 0);
        assert_eq!(rt.counters.malloc_count(), mallocs_before);
        assert_eq!(backend.steps(), 1);
        drop(backend);
    }

    #[test]
    fn upload_weights_streams_repacked_layout_with_zero_overlap() {
        let Ok(live_rad) = std::env::var("FERRITE_MODEL_PATH") else {
            eprintln!("skipping live .rad upload test: FERRITE_MODEL_PATH unset");
            return;
        };
        if !std::path::Path::new(&live_rad).exists() {
            eprintln!("skipping live .rad upload test: {live_rad} absent");
            return;
        }
        let _guard = FAKE_LIVE_LOCK.lock().unwrap();
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        // 8 MiB fake arena: the mini plan's repacked streams (~4 MiB) fit;
        // the fake shim's static block is 16 MiB, so every DMA stays in bounds.
        let mut backend =
            Gfx1201LiveBackend::new(rt.clone(), kernels, 8 << 20).expect("fake backend");
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        // One Plain entry, one affine raw-passthrough entry, one trellis
        // repack and one growing w4nl repack — the four upload transforms.
        let names = [
            "blk.0.ssm_conv1d.weight",
            "blk.0.ffn_gate_up_shexp.weight",
            "blk.0.ffn_gate_up_exps.0.weight",
            "blk.0.ffn_down_exps.0.weight",
        ];
        let mut placements: Vec<ferrite_weights::WeightPlacement> = Vec::new();
        for name in names {
            let idx = (0..rad.header().dir_count as usize)
                .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
                .expect("entry present");
            let e = rad.entry_by_name(name).expect("entry view");
            placements.push(ferrite_weights::WeightPlacement {
                entry_idx: idx,
                name: name.to_owned(),
                layer: e.layer,
                expert: e.expert,
                tier: MappingTier::VramResident,
                file_offset: e.offset,
                bytes: e.bytes,
                vram_offset: Some(0),
            });
        }
        let plan = WeightUploadPlan {
            placements,
            vram_total_bytes: 0,
            ple_table: None,
        };
        let (entries, _total) = compute_device_layout(&rad, &plan).expect("device layout");
        // The w4nl down expert stream DIFFERS from its file span
        // (598,288 B file -> 540,672 B device: per-row f32 scales become
        // per-64-K E4M3); the upload follows the device geometry exactly.
        let down_file = plan
            .placements
            .iter()
            .find(|p| p.name == "blk.0.ffn_down_exps.0.weight")
            .unwrap()
            .bytes;
        let down_entry = entries
            .iter()
            .find(|e| {
                plan.placements
                    .iter()
                    .any(|p| p.entry_idx == e.entry_idx && p.name == "blk.0.ffn_down_exps.0.weight")
            })
            .expect("down expert in layout");
        assert!(
            down_entry.layout.device_bytes != down_file,
            "w4nl device span {} must differ from the file span {down_file}",
            down_entry.layout.device_bytes
        );
        let expected: u64 = entries.iter().map(|e| e.layout.device_bytes).sum();
        let live_before = rt.counters.live_bytes();
        fake_reset(&rt);
        let uploaded = backend.upload_weights(&rad, &plan).expect("streaming upload");
        assert_eq!(uploaded, expected, "every device byte streamed exactly once");
        assert_eq!(
            fake_get(&rt, "htod") as usize,
            names.len(),
            "one H2D chunk per entry (all streams fit one staging chunk)"
        );
        assert_eq!(
            rt.counters.live_bytes(),
            live_before,
            "upload leaves zero extra VRAM allocated"
        );
        assert_eq!(
            fake_get(&rt, "free"),
            fake_get(&rt, "malloc"),
            "every temporary repack scratch buffer is freed"
        );
        // Read back the w4nl E4M3 scale plane from the fake arena: the
        // repacked companion table really landed at its device offset.
        let down_entry = entries
            .iter()
            .find(|e| {
                let p = plan.placements.iter().find(|p| p.entry_idx == e.entry_idx).unwrap();
                p.name == "blk.0.ffn_down_exps.0.weight"
            })
            .expect("down expert in layout");
        let scales_off = down_entry.layout.scales_offset.expect("w4nl has a scale plane");
        let mut probe = [0u8; 64];
        rt.memcpy_dtoh_async(
            probe.as_mut_ptr().cast::<std::ffi::c_void>(),
            (backend.arena.base_ptr() + down_entry.device_offset + scales_off)
                as *const std::ffi::c_void,
            probe.len(),
            backend.stream.handle(),
        )
        .expect("dtoh probe");
        backend.stream.synchronize().expect("sync probe");
        assert!(probe.iter().any(|&b| b != 0), "repacked E4M3 scales are non-zero");
    }

    #[test]
    fn pack_phase_args_binds_exact_scale_addresses() {
        let (scratch, mut bindings) = wave14_scratch_bindings(16);
        let base = 0x7F00_0000_0000u64;
        // Inject the device-route companion tables over the synthetic
        // plane bases the helper hardcodes.
        bindings.scale_addrs.insert(0xB000, 0xB400); // ssm_inz / attn_qg
        bindings.scale_addrs.insert(0xD000, 0xD400); // moe gate_up block
        bindings.scale_addrs.insert(0xE000, 0xE400); // moe down block
        bindings.scale_addrs.insert(0xE800, 0xEC00); // shared expert gate_up
        bindings.scale_addrs.insert(0x1_0000, 0x1_0800); // output.weight
        let cases: [(KernelStep, u64, u64); 6] = [
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_dense_i8_proj_bf16",
                    phase: PlanPhase::GdnInProj,
                    layer: Some(0),
                },
                0xB000,
                0xB400,
            ),
            (
                KernelStep {
                    ordinal: 1,
                    kernel: "ferrite_dense_i8_proj_bf16",
                    phase: PlanPhase::QsaQkvProj,
                    layer: Some(0),
                },
                0xB000,
                0xB400,
            ),
            (
                KernelStep {
                    ordinal: 2,
                    kernel: "ferrite_wmma_moe_trellis_grouped_m16",
                    phase: PlanPhase::MoeGateUp,
                    layer: Some(0),
                },
                0xD000,
                0xD400,
            ),
            (
                KernelStep {
                    ordinal: 3,
                    kernel: "ferrite_wmma_moe_w4nl_down_grouped_m16",
                    phase: PlanPhase::MoeDown,
                    layer: Some(0),
                },
                0xE000,
                0xE400,
            ),
            (
                KernelStep {
                    ordinal: 4,
                    kernel: "ferrite_shexp_i8_gate_up_silu_had",
                    phase: PlanPhase::SharedExpGateUp,
                    layer: Some(0),
                },
                0xE800,
                0xEC00,
            ),
            (
                KernelStep {
                    ordinal: 5,
                    kernel: "ferrite_lm_head_i8_argmax",
                    phase: PlanPhase::LmHead,
                    layer: Some(0),
                },
                0x1_0000,
                0x1_0800,
            ),
        ];
        for (step, codes, scales) in cases.iter() {
            let (ptrs, _) = pack_and_read(step, 16, 0x1000, base, &scratch, &bindings);
            assert_eq!(ptrs[2], *codes, "{}: codes slot", step.kernel);
            assert_eq!(ptrs[3], *scales, "{}: scale slot must be the EXACT table", step.kernel);
            assert_ne!(ptrs[2], ptrs[3], "{}: codes and scales must be distinct", step.kernel);
        }
        // Without scale bindings the legacy same-block fallback survives.
        let (scratch2, plain_bindings) = wave14_scratch_bindings(16);
        assert!(plain_bindings.scale_addrs.is_empty());
        let (ptrs, _) = pack_and_read(&cases[2].0, 16, 0x1000, base, &scratch2, &plain_bindings);
        assert_eq!(ptrs[2], 0xD000);
        assert_eq!(ptrs[3], 0xD000, "fallback keeps the Wave 16 same-block base");
    }

    // -- Wave 18: automated `.hip`-source parameter-count audit ------------

    /// Count top-level commas in a macro-expanded parameter list (the
    /// Wave 45A arg-macro bodies carry no comments or nested parens).
    fn hip_expansion_commas(bytes: &[u8]) -> usize {
        let mut depth = 0usize;
        let mut commas = 0usize;
        for &b in bytes {
            match b {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                b',' if depth == 0 => commas += 1,
                _ => {}
            }
        }
        commas
    }

    /// Parse every `extern "C" __global__ ... void <name>(...)` parameter
    /// count from one `.hip` source text. The scan skips `//` and `/* */`
    /// comments (several signatures carry `)` inside trailing comments) and
    /// counts top-level commas in the parameter list. A single-identifier
    /// parameter list is one of the argument macros (Wave 41A
    /// `FERRITE_W41_GDN_MULTI_ARGS`, Wave 45A `FERRITE_W45_*`): the count audits
    /// against the `#define` expansion, backslash continuations joined.
    fn parse_hip_params(src: &str, out: &mut HashMap<String, usize>) {
        const MARKER: &str = "extern \"C\" __global__";
        // Collect the argument macros first (backslash continuations joined
        // into one space-separated body).
        let mut defines: HashMap<String, String> = HashMap::new();
        let mut open: Option<(String, String)> = None;
        for line in src.lines() {
            if let Some((name, body)) = open.take() {
                let t = line.trim_end();
                match t.strip_suffix('\\') {
                    Some(cont) => open = Some((name, format!("{body} {}", cont.trim()))),
                    None => {
                        defines.insert(name, format!("{body} {}", t.trim()));
                    }
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("#define ") {
                let mut it = rest.splitn(2, char::is_whitespace);
                if let (Some(name), Some(first)) = (it.next(), it.next()) {
                    let first = first.trim();
                    match first.strip_suffix('\\') {
                        Some(cont) => open = Some((name.to_owned(), cont.trim().to_owned())),
                        None => {
                            if !first.is_empty() {
                                defines.insert(name.to_owned(), first.to_owned());
                            }
                        }
                    }
                }
            }
        }
        let bytes = src.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = src[from..].find(MARKER) {
            let mut i = from + rel + MARKER.len();
            let Some(vrel) = src[i..].find("void ") else { break };
            i += vrel + 5;
            let name_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let name = src[name_start..i].to_owned();
            assert!(!name.is_empty(), "{MARKER} with no kernel name");
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            assert_eq!(bytes.get(i), Some(&b'('), "{name}: '(' must follow the kernel name");
            let list_start = i + 1;
            let mut depth = 0usize;
            let mut commas = 0usize;
            let mut saw_token = false;
            i += 1;
            loop {
                assert!(i < bytes.len(), "{name}: unterminated parameter list");
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    while i < bytes.len() && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    i = src[i..].find("*/").map_or(bytes.len(), |o| i + o + 2);
                    continue;
                }
                match bytes[i] {
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' | b'}' => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    }
                    b',' if depth == 0 => commas += 1,
                    c if !c.is_ascii_whitespace() => saw_token = true,
                    _ => {}
                }
                i += 1;
            }
            out.insert(name, {
                let raw_list = src[list_start..i].trim();
                let mut params = if saw_token { commas + 1 } else { 0 };
                if saw_token && commas == 0 {
                    // A single-identifier parameter list is an argument
                    // macro: audit against its #define expansion.
                    if let Some(body) = defines.get(raw_list) {
                        params = hip_expansion_commas(body.as_bytes()) + 1;
                    }
                }
                params
            });
            from = i + 1;
        }
    }

    /// Every `extern "C" __global__` kernel name -> exact parameter count,
    /// parsed from the real `.hip` sources under `kernels/hip/gfx1201/`
    /// at test time (the single source of truth for the arg-count audit).
    fn hip_param_counts() -> &'static HashMap<String, usize> {
        static COUNTS: std::sync::OnceLock<HashMap<String, usize>> = std::sync::OnceLock::new();
        COUNTS.get_or_init(|| {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/hip/gfx1201");
            let mut files: Vec<_> = std::fs::read_dir(dir)
                .expect("kernels/hip/gfx1201 must exist")
                .map(|e| e.expect("dir entry").path())
                .filter(|p| p.extension().map_or(false, |e| e == "hip"))
                .collect();
            files.sort();
            assert!(files.len() >= 16, "the gfx1201 kernel dir carries 16+ .hip files");
            let mut map: HashMap<String, usize> = HashMap::new();
            for path in &files {
                let src = std::fs::read_to_string(path).expect("read .hip source");
                parse_hip_params(&src, &mut map);
            }
            assert!(map.len() >= 26, "the manifest carries 26 entry points, parsed {}", map.len());
            map
        })
    }

    /// The Wave 18 gate: EVERY GPU step of BOTH decode tapes (lean
    /// `compile_with_options` and full `compile_full_trunk`, at `T = 1` and
    /// `T = 5`) must pack EXACTLY the parameter count the compiled `.hip`
    /// source declares. This is the class of bug that SIGSEGVed
    /// `hipModuleLaunchKernel` on the live R9700 run: a short `kernelParams`
    /// array makes HIP read out of bounds. Zero mismatches, ever again.
    #[test]
    fn all_dispatched_kernels_match_exact_hip_param_counts() {
        let counts = hip_param_counts();
        // Every manifest entry point resolves from the .hip sources.
        for name in manifest_kernels() {
            assert!(counts.contains_key(name), "{name}: no .hip signature parsed");
        }
        // The five live SIGSEGV culprits carry their exact pinned counts.
        for (name, n) in [
            ("ferrite_gdn_recurrent_k128_v128", 12),
            ("ferrite_attn_qsa_decode_h256_gqa8_bs4_i8", 11),
            ("ferrite_moe_w4nl_down_i8", 10),
            ("ferrite_dflash2_tap_gather", 6),
            ("ferrite_dflash2_couple_verify", 9),
            ("ferrite_step_advance_v1", 5),
        ] {
            assert_eq!(counts.get(name), Some(&n), "{name}: exact .hip param count");
        }
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let host_phases = [
            PlanPhase::PlePrefetch,
            PlanPhase::PleInjectH2d,
            PlanPhase::DflashContext,
            PlanPhase::DflashQuery,
        ];
        for t in [1usize, 5] {
            let (scratch, bindings) = wave16_scratch_bindings(t);
            let base = 0x7F00_0000_0000u64;
            let opts = select_decode_options(t);
            for plan in [
                DecodeGraphPlan::compile_with_options(&cfg, opts),
                DecodeGraphPlan::compile_full_trunk(&cfg, opts),
            ] {
                for step in plan.steps.iter().filter(|s| !host_phases.contains(&s.phase)) {
                    let kernel = manifest_kernel_name(step.kernel);
                    let expected = *counts
                        .get(kernel)
                        .unwrap_or_else(|| panic!("{kernel}: .hip signature missing"));
                    let mut args = KernelArgs::new();
                    pack_phase_args(
                        &mut args, step, t, 0x1000, 0x2000, base, 0,
                        Some(&scratch), Some(&bindings),
                    );
                    assert_eq!(
                        args.count(),
                        expected,
                        "{kernel} (layer {:?}, phase {:?}) packs {} args, \
                         the .hip source declares {expected}",
                        step.layer,
                        step.phase,
                        args.count(),
                    );
                }
            }
        }
        // Wave 27A: the exact tape (PLE seam included) packs through the
        // REAL exact packer at T = 1, 5 and 16 — every GPU step's arg
        // count must match its compiled .hip signature. Wave 29A: T = 5
        // and T = 16 carry the fused HC fusions + the grouped-M16 MoE
        // (builder + grouped pair); T = 1 carries the fusions + the M=1
        // exact pair.
        let cfg_exact = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        for t in [1usize, 5, 16] {
            let (_scratch, mut bindings) = wave16_scratch_bindings(t);
            bindings.ple = Some(crate::layer_bindings::PleWeightAddrs {
                key_w: 0x40_0000,
                value_w: 0x41_0000,
                norm_key: 0x42_0000,
                norm_query: 0x43_0000,
                norm_conv: 0x44_0000,
                conv_w: 0x45_0000,
            });
            let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 30);
            let exact_scratch =
                ExactScratchLayout::carve_exact(&mut planner, &cfg_exact, t).expect("exact carve");
            let base = 0x7F00_0000_0000u64;
            let ctx = ExactStepCtx {
                control_dev: 0x1000,
                arena_base: base,
                batch_t: t,
                cfg: &cfg_exact,
                gdn_n_v_heads: 32,
                n_seqs: 1,
                seq: 0,
                state_seq: 0,
                spec: None,
                spec_block: 0,
                pk_moe: false,
            };
            let off = exact_offsets(&cfg_exact, 32);
            let plan = DecodeGraphPlan::build_exact_trunk(&cfg_exact, t);
            let tokens = exact_token_indices(&plan);
            for step in plan
                .steps
                .iter()
                .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
            {
                let kernel = manifest_kernel_name(step.kernel);
                let expected = *counts
                    .get(kernel)
                    .unwrap_or_else(|| panic!("{kernel}: no .hip signature parsed"));
                let mut args = KernelArgs::new();
                pack_exact_args(
                    &mut args,
                    step,
                    &ctx,
                    &exact_scratch,
                    &bindings,
                    &off,
                    tokens[step.ordinal],
                );
                assert_eq!(
                    args.count(),
                    expected,
                    "exact tape: {kernel} (layer {:?}, phase {:?}) packs {} args, \
                     the .hip source declares {expected}",
                    step.layer,
                    step.phase,
                    args.count(),
                );
            }
        }
    }

    /// Wave 30A: every batched step of the exact tape packs the trailing
    /// `t_total` = the tape width (the kernel clamps its tile with
    /// `min(tile, t_total - t0)`), the arg count matches the compiled
    /// `.hip` signature, and the tiled `grid.y` covers every token.
    /// Expected batched steps per tape: 183 at T = 2, 5, 16 (Wave 43A:
    /// the 40 shexp gate_up steps route to the EXACT INT8 WMMA batched
    /// twin at every T >= 2 — the Wave 30B single-kernel exception is
    /// retired; the Wave 32B HC gate companions route at T > 16 only and
    /// are verified kernel-direct by parity test 29; this restores the
    /// Wave 30A pre-collapse count of 183).
    #[test]
    fn w30a_batched_steps_pack_trailing_t_total() {
        let counts = hip_param_counts();
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        for t in [2usize, 5, 16] {
            let (_scratch, mut bindings) = wave16_scratch_bindings(t);
            bindings.ple = Some(crate::layer_bindings::PleWeightAddrs {
                key_w: 0x40_0000,
                value_w: 0x41_0000,
                norm_key: 0x42_0000,
                norm_query: 0x43_0000,
                norm_conv: 0x44_0000,
                conv_w: 0x45_0000,
            });
            let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 30);
            let exact_scratch =
                ExactScratchLayout::carve_exact(&mut planner, &cfg, t).expect("exact carve");
            let off = exact_offsets(&cfg, 32);
            let ctx = ExactStepCtx {
                control_dev: 0x1000,
                arena_base: 0x7F00_0000_0000,
                batch_t: t,
                cfg: &cfg,
                gdn_n_v_heads: 32,
                n_seqs: 1,
                seq: 0,
                state_seq: 0,
                spec: None,
                spec_block: 0,
                pk_moe: false,
            };
            let plan = DecodeGraphPlan::build_exact_trunk(&cfg, t);
            let tokens = exact_token_indices(&plan);
            let mut batched_seen = 0usize;
            for step in plan
                .steps
                .iter()
                .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
            {
                let kernel = manifest_kernel_name(step.kernel);
                let expected = *counts
                    .get(kernel)
                    .unwrap_or_else(|| panic!("{kernel}: no .hip signature parsed"));
                let mut args = KernelArgs::new();
                pack_exact_args(
                    &mut args,
                    step,
                    &ctx,
                    &exact_scratch,
                    &bindings,
                    &off,
                    tokens[step.ordinal],
                );
                let packed = args.count();
                assert_eq!(
                    packed,
                    expected,
                    "{kernel} (layer {:?}, phase {:?}) packs {} args, the .hip source declares {expected}",
                    step.layer,
                    step.phase,
                    packed
                );
                if is_batched_dense_kernel(kernel) {
                    batched_seen += 1;
                    assert_eq!(
                        args.at_u32(packed - 1),
                        t as u32,
                        "{kernel}: trailing t_total"
                    );
                    let (grid, _, _) = exact_dispatch_geometry(step, t, 32, &off, 1);
                    // Wave 34A: the TT = 16 trellis twin tiles 16 tokens per
                    // grid.y row; Wave 37A: the unified WMMA kernel tiles 16
                    // as well (ONE kernel for T = 2..16); Wave 38C: the two
                    // affine-i8 WMMA batched twins tile 16 as well; every
                    // other batched companion tiles 8.
                    let tile = if kernel == "ferrite_hc_up_mix_quant_i8_batched" {
                        // Wave 43A: the T_TILE = 4 / 256-thread companion.
                        4
                    } else if kernel == "ferrite_w83_dense_i8_proj_bf16_t128"
                        || kernel == "ferrite_w83_dense_i8_proj_f32_t128"
                        || kernel == "ferrite_w83_dense_i8_rowscale_bf16_t128"
                        || kernel == "ferrite_w84_hc_up_mix_pf3"
                    {
                        128
                    } else if kernel == "ferrite_w81_dense_i8_proj_bf16_t64"
                        || kernel == "ferrite_w81_dense_i8_proj_f32_t64"
                        || kernel == "ferrite_w88_dense_i8_proj_bf16_t128"
                        || kernel == "ferrite_w88_dense_i8_proj_f32_t128"
                        || kernel == "ferrite_w88_dense_i8_rowscale_bf16_t128"
                        || kernel == "ferrite_w81_trellis_u5_wmma_t64"
                        || kernel == "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
                        || kernel == "ferrite_w83_hc_down_inj_fp8_wmma_t64"
                        || kernel == "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
                        || kernel == "ferrite_w84_hc_down_inj_pf2"
                    {
                        64
                    } else if kernel == "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
                        || kernel == "ferrite_w66_trellis_u5_wmma_t32"
                        // Wave 55A / 81 Phase 2: T_TILE = 32 dual-M-tile twins.
                        || kernel == "ferrite_lm_head_i8_argmax_batched_t32"
                        || kernel == "ferrite_w81_hc_down_inj_fp8_wmma_t32"
                        || kernel == "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
                        || kernel == "ferrite_w83_dense_bf16_proj_wmma_t32"
                        || kernel == "ferrite_w85_hc_up_mix_pf4_quant_i8"
                        || kernel == "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"
                    {
                        32
                    } else if kernel == "ferrite_hc_down_inj_fp8_wmma"
                        || kernel == "ferrite_w81_hc_down_inj_fp8_wmma_lds"
                        || kernel == "ferrite_hc_up_mix_quant_i8_wmma"
                        || kernel == "ferrite_w56_hc_read_fused"
                        || kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"
                        || kernel == "ferrite_w71_hc_write_f32_norm_read_fused"
                        || kernel == "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
                        || kernel == "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
                        || kernel == "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
                        || kernel == "ferrite_dense_trellis_u5_proj_bf16_wmma"
                        || kernel == "ferrite_w66_trellis_u5_wmma"
                        || kernel == "ferrite_dense_i8_proj_bf16_batched"
                        || kernel == "ferrite_dense_i8_proj_f32_batched"
                        || kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
                        || kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16"
                        || kernel == "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
                        || kernel == "ferrite_w91_dense_bf16_proj_wmma_t16"
                        || kernel == "ferrite_lm_head_i8_argmax_batched"
                        // Wave 39C: the scalar lm_head twin tiles 8.
                        // Wave 43A: the EXACT INT8 WMMA shexp twin tiles 16.
                        || kernel == "ferrite_shexp_i8_gate_up_silu_had_batched"
                        // Wave 52A D3: the fused twin shares the T_TILE.
                        || kernel == "ferrite_shexp_i8_gate_up_silu_had_fused"
                    {
                        16
                    } else {
                        8
                    };
                    assert!(
                        (grid[1] as usize) * tile >= t,
                        "{kernel}: grid.y={} tiles x{tile} do not cover T={t}",
                        grid[1]
                    );
                } else {
                    // The single-token twins keep their exact (untiled)
                    // argument lists. Wave 30B exception: the batched
                    // gated-norm companion carries STRIDE parameters
                    // (no trailing t_total; grid.y = T covers every row).
                    assert!(
                        !kernel.ends_with("_batched")
                            || kernel == "ferrite_gdn_norm_gate_had_i8_batched",
                        "{kernel}"
                    );
                }
            }
            let qsa_kv_delta = if crate::forward_plan::w90_dense_t16_default() {
                20
            } else {
                0
            };
            let gdn_ab_w91_delta = if t <= 16 && crate::forward_plan::w91_gdn_ab_wmma_default() {
                30
            } else {
                0
            };
            assert_eq!(
                batched_seen,
                if (t >= 4 && t <= 8) || t >= 16 {
                    264 - qsa_kv_delta + gdn_ab_w91_delta
                } else {
                    183 - qsa_kv_delta + gdn_ab_w91_delta
                },
                "batched step count at T={t} (Wave 57A D1: the fused shexp gate_up swaps batched->fused INSIDE the same is_batched set at T <= 8 (net 0). Wave 59A D1: the fused HC read joins the set at T = 4..8 over the scalar singles (183 -> 264) and at T >= 16 over the WMMA pair (+81 vs the pair's +162); Wave 90 fused QSA KV drops 20 batched steps; Wave 91 WMMA GDN AB adds 30 batched steps for T<=16)"
            );
        }
    }

    /// Wave 29A fix (w29a-batch-stride): the chain prefill (runtime
    /// `n_seqs = 1`, state slot `state_seq = s`) and the batched decode
    /// (runtime `n_seqs = C`, replicated launch `seq = s`) must pack
    /// BIT-IDENTICAL pointers into every per-(layer, seq) persistent
    /// state plane — the carve is layer-major `[n_gdn|n_qsa, carved_ns,
    /// ...]`, so both modes must index `layer * carved_ns + seq` — and
    /// every (layer, seq) slot must be pairwise DISJOINT and stay inside
    /// its carved slice. Red before the fix: the conv history dropped
    /// the `carved_ns` layer factor and the state/pool slots indexed
    /// `ctx.n_seqs` (1 during prefill) instead of the carve width.
    #[test]
    fn batched_state_slots_match_between_prefill_and_decode() {
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let gdn_layers: Vec<usize> = (0..cfg.n_layers).filter(|l| l % 4 != 3).collect();
        let qsa_layers: Vec<usize> = (0..cfg.n_layers).filter(|l| l % 4 == 3).collect();
        assert_eq!(gdn_layers.len() + qsa_layers.len(), cfg.n_layers);
        assert!(!gdn_layers.is_empty() && !qsa_layers.is_empty());

        for c in [4usize, 16usize] {
            let (_scratch, mut bindings) = wave16_scratch_bindings(c);
            bindings.ple = Some(crate::layer_bindings::PleWeightAddrs {
                key_w: 0x40_0000,
                value_w: 0x41_0000,
                norm_key: 0x42_0000,
                norm_query: 0x43_0000,
                norm_conv: 0x44_0000,
                conv_w: 0x45_0000,
            });
            let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 31);
            let exact = ExactScratchLayout::carve_exact_batched(
                &mut planner,
                &cfg,
                c,
                c,
                EXACT_QSA_MAX_PAGES,
            )
            .expect("batched exact carve");
            assert_eq!(exact.n_seqs, c, "the carve records the per-seq width");
            let off = exact_offsets(&cfg, 32);

            // Pack one launch through the REAL exact packer and read
            // every argument slot back as u64 (the pointer slots).
            let pack = |phase: PlanPhase,
                        kernel: &'static str,
                        layer: Option<usize>,
                        ctx: &ExactStepCtx<'_>,
                        token_idx: u32|
                -> Vec<u64> {
                let step = KernelStep {
                    ordinal: 0,
                    kernel,
                    phase,
                    layer,
                };
                let mut args = KernelArgs::new();
                pack_exact_args(&mut args, &step, ctx, &exact, &bindings, &off, token_idx);
                let n = args.count();
                let raw = args.as_param_ptrs();
                (0..n)
                    .map(|i| unsafe { raw[i].cast::<u64>().read_unaligned() })
                    .collect()
            };

            // Every persistent state slot observed in BOTH modes:
            // (plane name, prefill pointer, slice lo, slice hi, slot
            // stride for the bounds check).
            let mut slots: Vec<(&str, u64, u64, u64, u64)> = Vec::new();
            for s in 0..c {
                // Chain prefill leg: batch_seqs = 1, one slot per seq.
                let ctx_prefill = ExactStepCtx {
                    control_dev: 0x1000,
                    arena_base: 0,
                    batch_t: 8,
                    cfg: &cfg,
                    gdn_n_v_heads: 32,
                    n_seqs: 1,
                    seq: 0,
                    state_seq: s as u32,
                    spec: None,
                    spec_block: 0,
                    pk_moe: false,
                };
                // Batched decode leg: replicated launch for seq s.
                let ctx_decode = ExactStepCtx {
                    control_dev: 0x1000,
                    arena_base: 0,
                    batch_t: c,
                    cfg: &cfg,
                    gdn_n_v_heads: 32,
                    n_seqs: c,
                    seq: s as u32,
                    state_seq: s as u32,
                    spec: None,
                    spec_block: 0,
                    pk_moe: false,
                };
                let mut record = |name: &'static str,
                                  pre: u64,
                                  dec: u64,
                                  slice: &ferrite_hal::arena::VramSlice,
                                  stride: u64| {
                    // Wave 30B: the decode leg packs the MULTISEQ layer
                    // base (slot 0); the kernel adds seq * stride. The
                    // pointer identity is base + s * stride == the chain
                    // prefill's slot-s pointer.
                    assert_eq!(
                        pre,
                        dec + s as u64 * stride,
                        "{name}: prefill {pre:#x} != decode base {dec:#x} + slot {s} * {stride:#x}"
                    );
                    slots.push((
                        name,
                        pre,
                        slice.byte_offset as u64,
                        (slice.byte_offset + slice.byte_len) as u64,
                        stride,
                    ));
                };
                for &l in &gdn_layers {
                    let hist_stride = 3u64 * off.conv_ch * 2;
                    let state_stride = 32u64 * 128 * 128 * 4;
                    let a = pack(
                        PlanPhase::ExactGdnConv,
                        "ferrite_gdn_conv1d_silu_exact",
                        Some(l),
                        &ctx_prefill,
                        0,
                    );
                    let b = pack(
                        PlanPhase::ExactGdnConv,
                        "ferrite_gdn_conv1d_silu_exact",
                        Some(l),
                        &ctx_decode,
                        s as u32,
                    );
                    record(
                        "gdn_conv_state_all",
                        a[3],
                        b[3],
                        &exact.gdn_conv_state_all,
                        hist_stride,
                    );
                    let a = pack(
                        PlanPhase::ExactGdnRecurrent,
                        "ferrite_gdn_recurrent_exact",
                        Some(l),
                        &ctx_prefill,
                        0,
                    );
                    let b = pack(
                        PlanPhase::ExactGdnRecurrent,
                        "ferrite_gdn_recurrent_exact",
                        Some(l),
                        &ctx_decode,
                        0,
                    );
                    record("gdn_state_all", a[6], b[6], &exact.gdn_state_all, state_stride);
                }
                for &l in &qsa_layers {
                    let heads = cfg.n_kv_heads as u64;
                    let hd = cfg.head_dim as u64;
                    // Wave 78A: the stride follows the carved capacity.
                    let pages_c = exact.qsa_pages.max(1) as u64;
                    let page_layer = pages_c * heads * (EXACT_QSA_PAGE_SLOTS as u64) * hd;
                    let scale_layer = pages_c * heads * (EXACT_QSA_PAGE_SLOTS as u64) * 4;
                    let a = pack(
                        PlanPhase::ExactQsaQkNormRopeKv,
                        "ferrite_qknorm_rope_kv_store_exact_i8",
                        Some(l),
                        &ctx_prefill,
                        0,
                    );
                    let b = pack(
                        PlanPhase::ExactQsaQkNormRopeKv,
                        "ferrite_qknorm_rope_kv_store_exact_i8",
                        Some(l),
                        &ctx_decode,
                        0,
                    );
                    record("qsa_k_pages_all", a[9], b[9], &exact.qsa_k_pages_all, page_layer);
                    record("qsa_k_scales_all", a[10], b[10], &exact.qsa_k_scales_all, scale_layer);
                    record("qsa_v_pages_all", a[11], b[11], &exact.qsa_v_pages_all, page_layer);
                    record("qsa_v_scales_all", a[12], b[12], &exact.qsa_v_scales_all, scale_layer);
                    let a = pack(
                        PlanPhase::ExactQsaAttn,
                        "ferrite_attn_qsa_exact_i8",
                        Some(l),
                        &ctx_prefill,
                        0,
                    );
                    let b = pack(PlanPhase::ExactQsaAttn, "ferrite_attn_qsa_exact_i8", Some(l), &ctx_decode, 0);
                    record("qsa_k_pages_all(attn)", a[2], b[2], &exact.qsa_k_pages_all, page_layer);
                    record("qsa_k_scales_all(attn)", a[3], b[3], &exact.qsa_k_scales_all, scale_layer);
                    record("qsa_v_pages_all(attn)", a[4], b[4], &exact.qsa_v_pages_all, page_layer);
                    record("qsa_v_scales_all(attn)", a[5], b[5], &exact.qsa_v_scales_all, scale_layer);
                }
                // PLE conv history: seq-major [carved_ns, 9, 8192] bf16.
                let ple_hist_stride = 9u64 * 8192 * 2;
                let a = pack(
                    PlanPhase::ExactPleConvInject,
                    "ferrite_ple_conv_inject_bf16",
                    None,
                    &ctx_prefill,
                    0,
                );
                let b = pack(
                    PlanPhase::ExactPleConvInject,
                    "ferrite_ple_conv_inject_bf16",
                    None,
                    &ctx_decode,
                    0,
                );
                record(
                    "ple_conv_hist_bf16",
                    a[3],
                    b[3],
                    &exact.ple_conv_hist_bf16,
                    ple_hist_stride,
                );
            }
            // Pairwise disjoint + strictly inside the carved slice:
            // every slot start must be unique per (plane, layer, seq),
            // and start + slot stride <= slice end.
            let mut seen: std::collections::HashSet<(&str, u64)> = std::collections::HashSet::new();
            for (plane, pre, lo, hi, stride) in &slots {
                assert!(*pre >= *lo && *pre + stride <= *hi, "{plane} slot {pre:#x} + {stride} escapes [{lo:#x}, {hi:#x})");
                assert!(seen.insert((*plane, *pre)), "{plane}: slots alias at {pre:#x}");
            }
            // Coverage: every (layer, seq) pair of every state plane was
            // observed in both modes.
            let n_gdn = gdn_layers.len();
            let n_qsa = qsa_layers.len();
            let count = |plane: &str| slots.iter().filter(|(p, ..)| *p == plane).count();
            assert_eq!(count("gdn_conv_state_all"), n_gdn * c);
            assert_eq!(count("gdn_state_all"), n_gdn * c);
            assert_eq!(count("qsa_k_pages_all"), n_qsa * c);
            assert_eq!(count("qsa_k_scales_all"), n_qsa * c);
            assert_eq!(count("qsa_v_pages_all"), n_qsa * c);
            assert_eq!(count("qsa_v_scales_all"), n_qsa * c);
            assert_eq!(count("ple_conv_hist_bf16"), c);
        }
    }

    #[test]
    fn exact_trunk_graph_fork_join_and_opt_out() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let t = 8usize;
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        assert!(!backend.graph_fork_enabled(), "Wave 89: graph_fork defaults OFF");
        backend.set_graph_fork(true);
        assert!(backend.graph_fork_enabled());
        let aux = backend.aux_stream_handle().expect("exact backend creates aux_stream");
        fake_set_aux_stream(&rt, aux);

        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs: Vec<&[u16]> = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];

        // Step 1 (eager): 40 FFN shexp_gate_up + shexp_down = 80 aux launches
        // (at T=8 shexp_gate is fused) + 10 QSA (1 fused KV when w90_dense_t16,
        // else k + v = 20) = 90 (or 100) aux launches.
        // 50 fork + 50 join = 100 event_record + 100 stream_wait_event calls.
        let expected_aux = if crate::forward_plan::w90_dense_t16_default() {
            90
        } else {
            100
        };
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 0, None)
            .unwrap();
        assert_eq!(fake_get(&rt, "aux_launch"), expected_aux);
        assert_eq!(fake_get(&rt, "event_record"), 100);
        assert_eq!(fake_get(&rt, "stream_wait_event"), 100);

        // Step 2 (graph capture): fork/join records into the single captured graph.
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, t, None)
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1);
        assert_eq!(fake_get(&rt, "end_capture"), 1);
        assert_eq!(fake_get(&rt, "aux_launch"), expected_aux);
        assert_eq!(fake_get(&rt, "event_record"), 100);
        assert_eq!(fake_get(&rt, "stream_wait_event"), 100);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 0, "whole-trunk graph launches on main stream");

        // FERRITE_GRAPH_FORK=0 equivalent: zero aux launches and zero fork/join events.
        backend.set_graph_fork(false);
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 2 * t, None)
            .unwrap();
        backend.set_exact_hip_graph(false);
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 3 * t, None)
            .unwrap();
        assert_eq!(fake_get(&rt, "aux_launch"), 0);
        assert_eq!(fake_get(&rt, "event_record"), 0);
        assert_eq!(fake_get(&rt, "stream_wait_event"), 0);
        fake_set_aux_stream(&rt, std::ptr::null_mut());
    }

    #[test]
    fn spec_restore_overlaps_on_aux_stream_and_skips_full_accept() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        let aux = backend.aux_stream_handle().expect("aux_stream");
        fake_set_aux_stream(&rt, aux);

        // Full accept: skips completely without touching aux_stream or events.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[8], 8).unwrap();
        assert_eq!(fake_get(&rt, "aux_launch"), 0);
        assert_eq!(fake_get(&rt, "event_record"), 0);
        assert_eq!(fake_get(&rt, "stream_wait_event"), 0);
        // wait_spec_restore is a no-op when nothing was queued.
        backend.wait_spec_restore().unwrap();
        assert_eq!(fake_get(&rt, "stream_wait_event"), 0);

        // Partial accept (eager seen == 1): runs on aux_stream, records
        // fork_event (main->aux) and restore_done_event (on aux).
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert!(fake_get(&rt, "aux_launch") > 0, "eager restore runs on aux_stream");
        assert_eq!(fake_get(&rt, "event_record"), 2, "fork_event + restore_done_event");
        assert_eq!(fake_get(&rt, "stream_wait_event"), 1, "aux waits on fork_event");

        // wait_spec_restore orders main_stream after restore_done_event, and
        // is idempotent on a second call.
        fake_reset(&rt);
        backend.wait_spec_restore().unwrap();
        assert_eq!(fake_get(&rt, "stream_wait_event"), 1, "main waits on restore_done_event");
        backend.wait_spec_restore().unwrap();
        assert_eq!(fake_get(&rt, "stream_wait_event"), 1, "second wait is a no-op");

        // Partial accept (graph seen == 2): captures & launches graph on aux_stream.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[4], 8).unwrap();
        assert_eq!(fake_get(&rt, "aux_launch"), 3, "3 restore twins captured on aux_stream");
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 1, "restore graph launched on aux_stream");
        assert_eq!(fake_get(&rt, "event_record"), 2);
        assert_eq!(fake_get(&rt, "stream_wait_event"), 1);

        // sync_stream() also drains pending aux_stream restore cleanly.
        fake_reset(&rt);
        backend.sync_stream().unwrap();
        assert_eq!(fake_get(&rt, "aux_stream_sync"), 1);
        fake_set_aux_stream(&rt, std::ptr::null_mut());
    }

    #[test]
    fn zero_copy_gdn_restore_skips_state_copy_and_tracks_slots() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        backend.set_zero_copy_gdn_restore(true);
        assert!(backend.zero_copy_gdn_restore_enabled());
        assert_eq!(backend.gdn_src_slots(), [-1, -1, -1, -1]);

        let aux = backend.aux_stream_handle().expect("aux_stream");
        fake_set_aux_stream(&rt, aux);

        // Call 1 (eager, seen == 1): mixed [partial, full, dead, partial].
        // Must update gdn_src_slots and NOT launch ferrite_gdn_recurrent_exact_commit.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3, 8, 0, 5], 8).unwrap();
        assert_eq!(backend.gdn_src_slots(), [2, -1, -1, 4]);
        backend
            .push_exact_control(StepControlSlot::default(), 8, &[0, 1, 2, 3])
            .unwrap();
        assert_eq!(backend.control_host.reserved, [3, 0, 0, 5]);
        backend.wait_spec_restore().unwrap();

        // Call 2 (graph capture, seen == 2): captures ONLY 2 kernels
        // (conv + ple), completely skipping ferrite_w58_spec_restore_state!
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[1, 4, 0, 8], 8).unwrap();
        assert_eq!(
            fake_get(&rt, "aux_launch"),
            2,
            "zero-copy restore captures only conv + ple (no 60/240 MiB state copy)"
        );
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 1);
        assert_eq!(backend.gdn_src_slots(), [0, 3, -1, -1]);
        backend
            .push_exact_control(StepControlSlot::default(), 8, &[0, 1, 2, 3])
            .unwrap();
        assert_eq!(backend.control_host.reserved, [1, 4, 0, 0]);
        backend.wait_spec_restore().unwrap();

        // Full accept after partial accept: must reset slots back to -1 even
        // though no restore kernels are launched!
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[8, 8, 8, 8], 8).unwrap();
        assert_eq!(fake_get(&rt, "aux_launch"), 0);
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 0);
        assert_eq!(backend.gdn_src_slots(), [-1, -1, -1, -1]);
        backend
            .push_exact_control(StepControlSlot::default(), 8, &[0, 1, 2, 3])
            .unwrap();
        assert_eq!(backend.control_host.reserved, [0, 0, 0, 0]);

        // Switching to prefill mode resets gdn_src_slots to -1.
        backend.restore_spec_state_seqs(&[2, 3, 4, 5], 8).unwrap();
        assert_eq!(backend.gdn_src_slots(), [1, 2, 3, 4]);
        backend.set_spec_anchor_mode(false);
        assert_eq!(backend.gdn_src_slots(), [-1, -1, -1, -1]);
        backend.set_spec_anchor_mode(true);

        // reset_all_decode_state also resets gdn_src_slots to -1.
        backend.restore_spec_state_seqs(&[6, 7, 2, 3], 8).unwrap();
        assert_eq!(backend.gdn_src_slots(), [5, 6, 1, 2]);
        backend.reset_all_decode_state(1).unwrap();
        assert_eq!(backend.gdn_src_slots(), [-1, -1, -1, -1]);

        fake_set_aux_stream(&rt, std::ptr::null_mut());
    }

    #[test]
    fn w75d_pk_moe_and_mall_prefetch_dispatch_and_arg_counts() {
        let counts = hip_param_counts();
        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let t = 8usize;
        let (_scratch, mut bindings) = wave16_scratch_bindings(t);
        bindings.ple = Some(crate::layer_bindings::PleWeightAddrs {
            key_w: 0x40_0000,
            value_w: 0x41_0000,
            norm_key: 0x42_0000,
            norm_query: 0x43_0000,
            norm_conv: 0x44_0000,
            conv_w: 0x45_0000,
        });
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 30);
        let exact_scratch =
            ExactScratchLayout::carve_exact(&mut planner, &cfg, t).expect("exact carve");
        let off = exact_offsets(&cfg, 32);

        for (pk_moe, mall_prefetch) in [(false, true), (true, false), (true, true)] {
            let ctx = ExactStepCtx {
                control_dev: 0x1000,
                arena_base: 0x7F00_0000_0000,
                batch_t: t,
                cfg: &cfg,
                gdn_n_v_heads: 32,
                n_seqs: 1,
                seq: 0,
                state_seq: 0,
                spec: None,
                spec_block: 0,
                pk_moe,
            };
            let plan = DecodeGraphPlan::build_exact_trunk_range_with_pk_moe(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                pk_moe,
            );
            let tokens = exact_token_indices(&plan);
            for step in plan
                .steps
                .iter()
                .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
            {
                let base_k = manifest_kernel_name(step.kernel);
                let kernel = if mall_prefetch {
                    mall_prefetch_kernel(base_k)
                } else {
                    base_k
                };
                let expected = *counts
                    .get(kernel)
                    .unwrap_or_else(|| panic!("{kernel}: no .hip signature parsed"));
                let mut step_eff = step.clone();
                step_eff.kernel = kernel;
                let (grid, block, _) = exact_dispatch_geometry(&step_eff, t, 32, &off, 1);
                if matches!(kernel, "ferrite_pk_moe_u4_t8" | "ferrite_pk_moe_u4_t8_pf") {
                    assert_eq!(grid, [56, 1, 1]);
                    assert_eq!(block, [256, 1, 1]);
                }
                let mut args = KernelArgs::new();
                pack_exact_args(
                    &mut args,
                    &step_eff,
                    &ctx,
                    &exact_scratch,
                    &bindings,
                    &off,
                    tokens[step.ordinal],
                );
                assert_eq!(
                    args.count(),
                    expected,
                    "pk={pk_moe} pf={mall_prefetch}: {kernel} packs {} args, .hip declares {expected}",
                    args.count()
                );
                if matches!(
                    step.phase,
                    PlanPhase::ExactHcWriteFfn | PlanPhase::ExactHcWriteF32AndGroupedRmsnorm
                ) && pk_moe
                {
                    let raw = args.as_param_ptrs();
                    let arg1 = unsafe { raw[1].cast::<u64>().read_unaligned() };
                    assert_eq!(
                        arg1,
                        0x7F00_0000_0000 + exact_scratch.moe_combined_f32.byte_offset as u64,
                        "pk_moe HC writer must consume moe_combined_f32"
                    );
                }
            }
        }

        // Verify live fake backend launch counts & aux_stream fork across all 4 quadrants.
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        let aux = backend.aux_stream_handle().expect("aux_stream");
        fake_set_aux_stream(&rt, aux);
        backend.set_exact_hip_graph(false);
        backend.set_graph_fork(true);

        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs: Vec<&[u16]> = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];

        fake_reset(&rt);
        backend.set_pk_moe(false);
        backend.set_mall_prefetch(false);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 0, None)
            .unwrap();
        let base_launches = fake_get(&rt, "launch");

        let expected_aux = if crate::forward_plan::w90_dense_t16_default() {
            90
        } else {
            100
        };
        for (pk, pf) in [(false, true), (true, false), (true, true)] {
            fake_reset(&rt);
            backend.set_pk_moe(pk);
            backend.set_mall_prefetch(pf);
            backend
                .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 0, None)
                .unwrap();
            let got_launches = fake_get(&rt, "launch");
            let expected_launches = if pk { base_launches - 80 } else { base_launches };
            assert_eq!(got_launches, expected_launches, "launch count for pk={pk} pf={pf}");
            assert_eq!(
                fake_get(&rt, "aux_launch"),
                expected_aux,
                "shexp+qsa fork intact for pk={pk} pf={pf}"
            );
        }
        fake_set_aux_stream(&rt, std::ptr::null_mut());
    }

    #[test]
    fn w79c_qsa_splitkv4_geometry_and_dispatch() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let step = KernelStep {
            ordinal: 0,
            layer: Some(3),
            phase: PlanPhase::ExactQsaAttn,
            kernel: "ferrite_w79c_attn_qsa_exact_i8_splitkv4",
        };
        let (grid, block, lds) = exact_dispatch_geometry(&step, 8, 32, &off, 1);
        assert_eq!(grid, [16, 8, 1]);
        assert_eq!(block, [128, 1, 1]);
        assert_eq!(lds, 0);

        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake table");
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.set_exact_hip_graph(false);
        backend.set_qsa_splitkv4(true);
        assert!(backend.qsa_splitkv4_enabled());
        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs: Vec<&[u16]> = vec![emb_row.as_slice(); 8];
        let ids = vec![7i64; 8];
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 0, None)
            .expect("splitkv4 exact trunk step must succeed");
        assert!(fake_get(&rt, "launch") > 0);
    }


    #[test]
    fn async_gdn_commit_rotates_ctrl_slots_without_inflight_sync() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        assert!(!backend.async_gdn_commit_enabled(), "default off for A/B");
        backend.set_async_gdn_commit(true);
        assert!(backend.async_gdn_commit_enabled());
        let aux = backend.aux_stream_handle().expect("aux_stream");
        fake_set_aux_stream(&rt, aux);

        // Five back-to-back partial accepts, NO wait_spec_restore between
        // them (the worst case for the old single-slot inflight guard).
        // Call 1: key A seen 1 -> eager burst on aux.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert!(fake_get(&rt, "aux_launch") > 0, "eager restore on aux");
        assert_eq!(
            fake_get(&rt, "htod"),
            if crate::forward_plan::w90_gdn_fp16snap_default() {
                1
            } else {
                0
            },
            "fp16snap restore reads ctrl_n via H2D; legacy exact_commit bakes n_commits"
        );
        // Call 2: key A seen 2 -> capture slot-A graph + ctrl-A H2D, toggle
        // flips to slot B. NO guard sync despite call 1's pending restore.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "slot-A graph captures");
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 1);
        assert_eq!(fake_get(&rt, "htod"), 1, "ctrl-A H2D outside the graph");
        assert_eq!(fake_get(&rt, "aux_stream_sync"), 0, "rotation skips the guard");
        assert_eq!(fake_get(&rt, "stream_sync"), 0, "no main sync either");
        // Call 3: slot B first call -> eager burst again (B's key seen 1).
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[4], 8).unwrap();
        assert!(fake_get(&rt, "aux_launch") > 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 0);
        // Call 4: key B seen 2 -> capture slot-B graph + ctrl-B H2D.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[4], 8).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1, "slot-B graph captures");
        assert_eq!(fake_get(&rt, "htod"), 1, "ctrl-B H2D outside the graph");
        assert_eq!(fake_get(&rt, "aux_stream_sync"), 0);
        assert_eq!(fake_get(&rt, "stream_sync"), 0);
        // Call 5: back to slot A: PURE replay while call 4's ctrl-B H2D is
        // still in flight — the alternating slots make the guard unnecessary.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[5], 8).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 0, "no recapture");
        assert_eq!(fake_get(&rt, "launch"), 0, "pure replay");
        assert_eq!(fake_get(&rt, "aux_graph_launch"), 1);
        assert_eq!(fake_get(&rt, "htod"), 1, "ctrl-A H2D rides the replay");
        assert_eq!(
            fake_get(&rt, "aux_stream_sync"),
            0,
            "the in-flight slot-B H2D needs no sync before the slot-A overwrite"
        );
        assert_eq!(fake_get(&rt, "stream_sync"), 0);
        assert_eq!(backend.spec_restore_captures(), 2, "one graph per slot");
        assert_eq!(backend.spec_restore_replays(), 3, "calls 2, 4, 5");

        // Flag OFF (graphs cleared by the switch): the THIRD back-to-back
        // restore hits the inflight guard and syncs aux before overwriting
        // the single pinned staging — the behavior the rotation removes.
        backend.set_async_gdn_commit(false);
        assert!(!backend.async_gdn_commit_enabled());
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).unwrap();
        assert!(
            fake_get(&rt, "aux_stream_sync") + fake_get(&rt, "stream_sync") >= 1,
            "flag-off consecutive restores keep the inflight-guard sync"
        );
        fake_set_aux_stream(&rt, std::ptr::null_mut());
    }

    /// Wave 75E B: `FERRITE_GDN_FAST_MID` ON skips the pre-step PLE snapshot
    /// exactly and only on T=1 spec-anchor verify blocks (where every
    /// n_commit is 0 or >= block_len, so the restore launches NOTHING and
    /// the snapshot is provably never read). Flag OFF keeps the copy.
    #[test]
    fn gdn_fast_mid_skips_only_t1_pre_step_snapshot() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        assert!(!backend.gdn_fast_mid_enabled(), "default off for A/B");

        // Flag OFF: the T=1 snapshot still runs (one D2D copy launch).
        fake_reset(&rt);
        backend.snapshot_spec_state(1).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 1, "flag off: snapshot copies");

        backend.set_gdn_fast_mid(true);
        assert!(backend.gdn_fast_mid_enabled());
        // Chain mode (batch_seqs = 1): T=1 skips, T>=2 does not.
        assert!(backend.skip_pre_step_snapshot(1));
        assert!(!backend.skip_pre_step_snapshot(2));
        assert!(!backend.skip_pre_step_snapshot(8));
        fake_reset(&rt);
        backend.snapshot_spec_state(1).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 0, "T=1 skip launches nothing");
        fake_reset(&rt);
        backend.snapshot_spec_state(8).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 1, "T=8 keeps the snapshot");

        // Batched spec (batch_seqs = 4): block_len = batch_tokens / 4.
        // Direct field write: the fake carve here is n_seqs = 1, so
        // set_batch_seqs(4) would reject it.
        backend.batch_seqs = 4;
        assert!(backend.skip_pre_step_snapshot(4), "4 rows = 4xT1");
        assert!(!backend.skip_pre_step_snapshot(8), "4 rows x T2");
        backend.batch_seqs = 1;

        // Prefill-capture mode never snapshots anyway: the skip predicate
        // stays false there (the anchor-mode gate already returns early).
        backend.set_spec_anchor_mode(false);
        assert!(!backend.skip_pre_step_snapshot(1), "non-anchor: gate elsewhere");
        backend.set_spec_anchor_mode(true);
    }

    /// Wave 76C regression: the spec verify tape must select the SAME fast
    /// kernel sequence at every batched width T=4..=8. The live T=5/T=6
    /// verify spike came from a width-specific slow route (the Wave 73A
    /// FAST6 branch inside `ferrite_dense_i8_proj_bf16_batched_scalar`); this
    /// pins the tape-level selection so no T<=6-only slow route can return
    /// unnoticed.
    #[test]
    fn w76c_verify_tape_selection_uniform_across_widths() {
        let _env_guard = crate::forward_plan::env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let tape = |t: usize| -> Vec<String> {
            let s0 = DecodeGraphPlan::build_exact_trunk_spec(&cfg, t, 0, 1, false);
            let s1 = DecodeGraphPlan::build_exact_trunk_spec(&cfg, t, 1, cfg.n_layers, true);
            s0.steps
                .iter()
                .chain(s1.steps.iter())
                .map(|s| s.kernel.to_string())
                .collect()
        };
        let t7 = tape(7);
        let expected_dense_k = if crate::forward_plan::w90_dense_t16_default() {
            "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
        } else {
            "ferrite_dense_i8_proj_bf16_batched_scalar"
        };
        assert!(t7.iter().any(|k| k == expected_dense_k));
        for t in [4usize, 5, 6, 8] {
            assert_eq!(tape(t), t7, "T={t} spec tape diverged from T=7");
        }
    }

    /// Wave 76C regression: every verify width T=1..=8 must reach hipGraph
    /// capture on its second call and replay from its third call onward —
    /// zero uncaptured eager fallbacks once a key has been seen twice.
    #[test]
    fn w76c_graph_capture_covers_all_verify_widths() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        backend.set_spec_anchor_mode(true);
        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        for t in 1..=8usize {
            let refs: Vec<&[u16]> = vec![emb_row.as_slice(); t];
            let ids = vec![7i64; t];
            for call in 1..=4usize {
                fake_reset(&rt);
                backend
                    .execute_exact_trunk_step_with_embeddings(
                        StepControlSlot::default(),
                        &refs,
                        &ids,
                        0,
                        None,
                    )
                    .unwrap();
                match call {
                    1 => {
                        assert_eq!(fake_get(&rt, "begin_capture"), 0, "T={t} call 1 must not capture");
                        assert_eq!(fake_get(&rt, "graph_launch"), 0, "T={t} call 1 must not replay");
                        assert!(fake_get(&rt, "launch") > 0, "T={t} call 1 runs eager");
                    }
                    2 => {
                        assert_eq!(fake_get(&rt, "begin_capture"), 1, "T={t} call 2 must capture");
                        assert_eq!(fake_get(&rt, "instantiate"), 1, "T={t} call 2 must instantiate");
                        assert_eq!(fake_get(&rt, "graph_launch"), 1, "T={t} call 2 must launch the graph");
                    }
                    _ => {
                        assert_eq!(fake_get(&rt, "graph_launch"), 1, "T={t} call {call} must replay");
                        // Wave 89: snapshot_spec_state (ferrite_dflash_copy_bf16) and
                        // ferrite_w86_hc_enter_broadcast_bf16 (T >= 4) now ride inside
                        // the captured trunk HIP graph, so replay runs with 0
                        // eager kernel launches outside hipGraphLaunch.
                        assert_eq!(
                            fake_get(&rt, "launch"),
                            0,
                            "T={t} call {call}: uncaptured eager fallback beyond hipGraphLaunch"
                        );
                    }
                }
            }
        }
        assert_eq!(backend.exact_graph_count(), 8, "one graph per verify width T=1..=8");
        assert_eq!(backend.exact_hip_graph_replays(), 24, "calls 2..=4 of every width replay");
    }

    #[test]
    fn w84_wide_prefill_arg_counts_and_geometry() {
        let counts = hip_param_counts();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let (_scratch, mut bindings) = wave16_scratch_bindings(256);
        bindings.ple = Some(crate::layer_bindings::PleWeightAddrs {
            key_w: 0x40_0000,
            value_w: 0x41_0000,
            norm_key: 0x42_0000,
            norm_query: 0x43_0000,
            norm_conv: 0x44_0000,
            conv_w: 0x45_0000,
        });
        for t in [256usize, 1024usize, 2048usize] {
            let mut planner = ferrite_hal::arena::VramArenaPlanner::new(2usize << 30);
            let exact_scratch =
                ExactScratchLayout::carve_exact(&mut planner, &cfg, t).expect("exact carve");
            let ctx = ExactStepCtx {
                control_dev: 0x1000,
                arena_base: 0x7F00_0000_0000,
                batch_t: t,
                cfg: &cfg,
                gdn_n_v_heads: 32,
                n_seqs: 1,
                seq: 0,
                state_seq: 0,
                spec: None,
                spec_block: 0,
                pk_moe: false,
            };
            let plan = DecodeGraphPlan::build_exact_trunk_range_with_options(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                false,
                true,
                true,
            );
            let tokens = exact_token_indices(&plan);
            let expected_ks = hc_pf2_ks(t);
            for step in plan
                .steps
                .iter()
                .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
            {
                let kernel = manifest_kernel_name(step.kernel);
                assert!(
                    !matches!(
                        kernel,
                        "ferrite_w84_moe_dotrun_dn_m64_atomic" | "ferrite_w84_moe_dotrun_dn_m128_atomic"
                    ),
                    "T={t}: atomic MoE down {kernel} must not be dispatched"
                );
                let expected = *counts
                    .get(kernel)
                    .unwrap_or_else(|| panic!("{kernel}: no .hip signature parsed"));
                let mut args = KernelArgs::new();
                pack_exact_args(
                    &mut args,
                    step,
                    &ctx,
                    &exact_scratch,
                    &bindings,
                    &off,
                    tokens[step.ordinal],
                );
                assert_eq!(
                    args.count(),
                    expected,
                    "T={t}: {kernel} (layer {:?}, phase {:?}) packs {} args, .hip declares {expected}",
                    step.layer,
                    step.phase,
                    args.count(),
                );
                let (grid, block, _) = exact_dispatch_geometry(step, t, 32, &off, 1);
                match kernel {
                    "ferrite_w85_hc_pf2_prep_fp8" => {
                        assert_eq!(grid, [256, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w85_hc_down_inj_pf2_bal" => {
                        assert_eq!(grid, [(t as u32).div_ceil(64), expected_ks, 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(unsafe { raw[11].cast::<u32>().read_unaligned() }, expected_ks);
                        if step.phase == PlanPhase::ExactFinalNorm {
                            assert_eq!(unsafe { raw[2].cast::<u64>().read_unaligned() }, 0);
                            assert_eq!(unsafe { raw[5].cast::<u64>().read_unaligned() }, 0);
                        }
                    }
                    "ferrite_w85_hc_down_reduce" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(unsafe { raw[7].cast::<u32>().read_unaligned() }, expected_ks);
                        if step.phase == PlanPhase::ExactFinalNorm {
                            assert_eq!(unsafe { raw[2].cast::<u64>().read_unaligned() }, 0);
                        }
                    }
                    "ferrite_w85_hc_up_mix_pf4_quant_i8" => {
                        assert_eq!(grid, [(off.hidden / 128) as c_uint, (t as u32).div_ceil(32), 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        let do_fwht = unsafe { raw[7].cast::<i32>().read_unaligned() };
                        assert_eq!(do_fwht, if step.phase == PlanPhase::ExactFinalNorm { 0 } else { 1 });
                    }
                    "ferrite_w82_moe_dotrun_gu_m64" => {
                        assert_eq!(grid, [8, exact_moe_max_groups_m64(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                    }
                    "ferrite_moe_mid_fwht128_quant_i8" => {
                        assert_eq!(grid, [t as u32 * 8, 1, 1]);
                        assert_eq!(block, [128, 1, 1]);
                    }
                    "ferrite_w84_moe_dotrun_gu_m128_split_bf16" => {
                        assert_eq!(grid, [16, exact_moe_max_groups_m128(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                    }
                    "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8" => {
                        assert_eq!(grid, [t as u32 * 8, 1, 1]);
                        assert_eq!(block, [128, 1, 1]);
                    }
                    "ferrite_w85_moe_dotrun_dn_m64_bf16" => {
                        assert_eq!(grid, [32, exact_moe_max_groups_m64(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(
                            unsafe { raw[9].cast::<u64>().read_unaligned() },
                            0x7F00_0000_0000 + exact_scratch.moe_slot_f32.byte_offset as u64
                        );
                    }
                    "ferrite_w85_moe_dotrun_dn_m128_bf16" => {
                        assert_eq!(grid, [32, exact_moe_max_groups_m128(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(
                            unsafe { raw[9].cast::<u64>().read_unaligned() },
                            0x7F00_0000_0000 + exact_scratch.moe_slot_f32.byte_offset as u64
                        );
                    }
                    "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w85_hc_write_residual_bf16_slots" => {
                        assert_eq!(grid, [(off.hidden / 256) as c_uint, t as u32, 1]);
                        assert_eq!(block, [32, 1, 1]);
                    }
                    "ferrite_w87_hc_grouped_rmsnorm_scale_only" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w87_hc_write_bf16_slots_scale_1cta" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w87_hc_write_attn_scale_1cta" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w87_hc_down_inj_pf2_bal_nonorm" => {
                        assert_eq!(grid, [(t as u32).div_ceil(64), expected_ks, 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        let wadd = unsafe { raw[8].cast::<f32>().read_unaligned() };
                        assert_eq!(wadd, EXACT_WADD);
                        assert_eq!(unsafe { raw[14].cast::<u32>().read_unaligned() }, expected_ks);
                        if step.phase == PlanPhase::ExactFinalNorm {
                            assert_eq!(unsafe { raw[4].cast::<u64>().read_unaligned() }, 0);
                            assert_eq!(unsafe { raw[7].cast::<u64>().read_unaligned() }, 0);
                        }
                    }
                    "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm" => {
                        assert_eq!(grid, [(off.hidden / 128) as c_uint, (t as u32).div_ceil(32), 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        let wadd = unsafe { raw[8].cast::<f32>().read_unaligned() };
                        assert_eq!(wadd, EXACT_WADD);
                        let do_fwht = unsafe { raw[10].cast::<i32>().read_unaligned() };
                        assert_eq!(do_fwht, if step.phase == PlanPhase::ExactFinalNorm { 0 } else { 1 });
                    }
                    "ferrite_w88_hc_pf2_prep_fp8_norm" => {
                        assert_eq!(grid, [256, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        let wadd = unsafe { raw[5].cast::<f32>().read_unaligned() };
                        assert_eq!(wadd, EXACT_WADD);
                        if step.phase == PlanPhase::ExactFinalNorm {
                            assert_eq!(unsafe { raw[6].cast::<u64>().read_unaligned() }, 0);
                            assert_eq!(unsafe { raw[9].cast::<u64>().read_unaligned() }, 0);
                        }
                    }
                    "ferrite_w88_hc_down_inj_pf2_bal_folded" => {
                        assert_eq!(grid, [(t as u32).div_ceil(64), 4, 1]);
                        assert_eq!(block, [256, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(unsafe { raw[9].cast::<u32>().read_unaligned() }, 4);
                        if step.phase == PlanPhase::ExactFinalNorm {
                            assert_eq!(unsafe { raw[3].cast::<u64>().read_unaligned() }, 0);
                        }
                    }
                    "ferrite_w88_moe_dotrun_gu_m128_split_bf16" => {
                        assert_eq!(grid, [16, exact_moe_max_groups_m128(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                    }
                    "ferrite_w88_moe_dotrun_dn_m128_bf16_nt" => {
                        assert_eq!(grid, [32, exact_moe_max_groups_m128(t as u32), 1]);
                        assert_eq!(block, [128, 1, 1]);
                        let raw = args.as_param_ptrs();
                        assert_eq!(
                            unsafe { raw[9].cast::<u64>().read_unaligned() },
                            0x7F00_0000_0000 + exact_scratch.moe_slot_f32.byte_offset as u64
                        );
                    }
                    "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt" => {
                        assert_eq!(grid, [t as u32, 1, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w88_gdn_wy_scan_c64_v4" => {
                        assert_eq!(grid, [4, 32, 1]);
                        assert_eq!(block, [256, 1, 1]);
                    }
                    "ferrite_w88_dense_i8_proj_bf16_t128"
                    | "ferrite_w88_dense_i8_proj_f32_t128"
                    | "ferrite_w88_dense_i8_rowscale_bf16_t128" => {
                        assert!(grid[1] >= (t as u32).div_ceil(64));
                        assert_eq!(block, [256, 1, 1]);
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(exact_kernel_block_threads("ferrite_w84_qsa_select_top512_1024"), 1024);
        assert_eq!(exact_kernel_block_threads("ferrite_w86_hc_enter_broadcast_bf16"), 32);
        assert_eq!(kernel_block_threads("ferrite_w86_hc_enter_broadcast_bf16"), 32);
        assert_eq!(exact_kernel_block_threads("ferrite_qsa_index_bkey_update_bf16"), 128);
        assert_eq!(kernel_block_threads("ferrite_qsa_index_bkey_update_bf16"), 128);
    }

    #[test]
    fn w86_hc_enter_broadcast_and_kv_only_pack_and_dispatch() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(2usize << 30);
        let exact_scratch = ExactScratchLayout::carve_exact(&mut planner, &cfg, 256).expect("carve");
        let (_scratch, bindings) = wave16_scratch_bindings(256);
        let off = exact_offsets(&cfg, 32);
        let ctx = ExactStepCtx {
            control_dev: 0x1000,
            arena_base: 0x7F00_0000_0000,
            batch_t: 256,
            cfg: &cfg,
            gdn_n_v_heads: 32,
            n_seqs: 1,
            seq: 0,
            state_seq: 0,
            spec: None,
            spec_block: 0,
            pk_moe: false,
        };
        let kv_step = KernelStep {
            ordinal: 0,
            kernel: "ferrite_qknorm_rope_kv_store_exact_i8",
            phase: PlanPhase::ExactQsaKvOnlyNormStore,
            layer: Some(cfg.n_layers - 1),
        };
        let (kv_grid, kv_block, _) = exact_dispatch_geometry(&kv_step, 256, 32, &off, 1);
        assert_eq!(kv_grid, [256, 2, 1]);
        assert_eq!(kv_block, [256, 1, 1]);
        let mut kv_args = KernelArgs::new();
        let kv_argc = pack_exact_args(&mut kv_args, &kv_step, &ctx, &exact_scratch, &bindings, &off, 0);
        assert_eq!(kv_argc, 19);
        assert_eq!(kv_args.at_u32(16), 0, "kv_only_last_layer passes n_q_heads = 0");
        assert_eq!(kv_args.at_u32(17), cfg.n_kv_heads as u32);

        let bkey_step = KernelStep {
            ordinal: 1,
            kernel: "ferrite_qsa_index_bkey_update_bf16",
            phase: PlanPhase::ExactQsaIdxKeyOnly,
            layer: Some(cfg.n_layers - 1),
        };
        let (bk_grid, bk_block, _) = exact_dispatch_geometry(&bkey_step, 256, 32, &off, 1);
        assert_eq!(bk_grid[1..], [1, 1]);
        assert!(bk_grid[0] >= 65);
        assert_eq!(bk_block, [128, 1, 1]);
        let mut bk_args = KernelArgs::new();
        let bk_argc = pack_exact_args(&mut bk_args, &bkey_step, &ctx, &exact_scratch, &bindings, &off, 0);
        assert_eq!(bk_argc, 11);
        assert_eq!(bk_args.at_u32(7), 256);

        // Fake live runtime verification for inject_token_embeddings_hc_enter_h2d:
        // n = 32 uses 1x H2D + 1 GPU broadcast launch; n = 1 uses 4x H2D + 0 launches.
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            32,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        let emb_row = vec![0x3C00u16; cfg.hidden_size];

        let refs_1 = vec![emb_row.as_slice(); 1];
        fake_reset(&rt);
        backend.inject_token_embeddings_hc_enter_h2d(&refs_1).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 0, "n=1 must not launch broadcast kernel");
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (cfg.hc_count * cfg.hidden_size * 2) as i64
        );

        let refs_32 = vec![emb_row.as_slice(); 32];
        fake_reset(&rt);
        backend.inject_token_embeddings_hc_enter_h2d(&refs_32).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 1, "n=32 must launch w86 hc_enter broadcast");
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (32 * cfg.hidden_size * 2) as i64
        );

        let refs_8 = vec![emb_row.as_slice(); 8];
        fake_reset(&rt);
        backend.inject_token_embeddings_hc_enter_h2d(&refs_8).unwrap();
        assert_eq!(fake_get(&rt, "launch"), 0, "n=8 keeps pure graph decode without extra uncaptured broadcast");
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (8 * cfg.hc_count * cfg.hidden_size * 2) as i64
        );
    }

    #[test]
    fn w87_lm_argmax_gpu_topk_fallback_and_pinned_ckpt_restore() {
        let counts = hip_param_counts();
        assert_eq!(counts.get("ferrite_w87_lm_head_reduce_argmax"), Some(&6));
        assert_eq!(counts.get("ferrite_w88_lm_head_reduce_topk64"), Some(&8));
        assert_eq!(exact_kernel_block_threads("ferrite_w87_lm_head_reduce_argmax"), 256);
        assert_eq!(kernel_block_threads("ferrite_w87_lm_head_reduce_argmax"), 256);
        assert_eq!(exact_kernel_block_threads("ferrite_w88_lm_head_reduce_topk64"), 256);
        assert_eq!(kernel_block_threads("ferrite_w88_lm_head_reduce_topk64"), 256);

        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let t = 8usize;
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        assert!(backend.lm_argmax_gpu_enabled());
        assert!(backend.lm_topk_gpu_enabled());
        assert!(backend.hc_nonorm_enabled());
        assert!(!backend.wide_hip_graph_enabled());
        assert!(!backend.w88_qsa_lds_enabled());

        let emb_row = vec![0x3C00u16; cfg.hidden_size];
        let refs = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];
        fake_reset(&rt);
        let out = backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 0, None)
            .expect("lm_topk_gpu step");
        assert_eq!(out.len(), t);
        assert_eq!(
            fake_get(&rt, "last_dtoh_bytes"),
            (t * 64 * std::mem::size_of::<i32>()) as i64,
            "lm_topk_gpu reads only t * 64 * 4 B topk buffer"
        );
        assert!(backend.host_topk_synced.get());
        assert!(!backend.host_partials_synced.get());

        // Wave 88: k <= 64 reads directly from pinned host_topk_* with ZERO D2H.
        fake_reset(&rt);
        let _ = backend.lm_head_topk_from_last_step(0, 64);
        assert_eq!(fake_get(&rt, "dtoh"), 0);
        let _ = backend.lm_head_topk_from_last_step(1, 32);
        assert_eq!(fake_get(&rt, "dtoh"), 0);

        // Requesting k > 64 falls back to lazy partial D2H once, then reuses.
        fake_reset(&rt);
        let _ = backend.lm_head_topk_from_last_step(0, 65);
        assert_eq!(fake_get(&rt, "dtoh"), 2);
        assert!(backend.host_partials_synced.get());

        // Opting out of lm_topk_gpu restores Wave 87 argmax-only 4 B/tok D2H + lazy partials.
        backend.set_lm_topk_gpu(false);
        assert!(!backend.lm_topk_gpu_enabled());
        fake_reset(&rt);
        let out_w87 = backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, t, None)
            .expect("lm_argmax_gpu step");
        assert_eq!(out_w87.len(), t);
        assert_eq!(
            fake_get(&rt, "last_dtoh_bytes"),
            (t * std::mem::size_of::<i32>()) as i64,
            "lm_argmax_gpu reads only t * 4 B argmax ids"
        );
        assert!(!backend.host_topk_synced.get());
        assert!(!backend.host_partials_synced.get());
        fake_reset(&rt);
        let _ = backend.lm_head_topk_from_last_step(0, 64);
        assert_eq!(fake_get(&rt, "dtoh"), 2);
        assert!(backend.host_partials_synced.get());
        fake_reset(&rt);
        let _ = backend.lm_head_topk_from_last_step(1, 64);
        assert_eq!(fake_get(&rt, "dtoh"), 0);

        // Save + restore checkpoint stages through pinned host_ckpt_staging and roundtrips bit-exactly.
        let ckpt = backend.save_recurrent_checkpoint().expect("save ckpt");
        assert!(backend.host_ckpt_staging.is_some());
        fake_reset(&rt);
        backend.restore_recurrent_checkpoint(&ckpt).expect("restore ckpt");
        assert_eq!(fake_get(&rt, "htod"), 4);
        let ckpt2 = backend.save_recurrent_checkpoint().expect("save ckpt 2");
        assert_eq!(ckpt.gdn_state, ckpt2.gdn_state);
        assert_eq!(ckpt.gdn_conv_state, ckpt2.gdn_conv_state);
        assert_eq!(ckpt.ple_conv_hist, ckpt2.ple_conv_hist);
        assert_eq!(ckpt.qsa_idx_tail_k, ckpt2.qsa_idx_tail_k);

        // Opting out of hc_nonorm and lm_argmax_gpu clears graphs and restores legacy readback.
        backend.set_hc_nonorm(false);
        backend.set_lm_argmax_gpu(false);
        assert!(!backend.hc_nonorm_enabled());
        assert!(!backend.lm_argmax_gpu_enabled());
        fake_reset(&rt);
        let out_legacy = backend
            .execute_exact_trunk_step_with_embeddings(StepControlSlot::default(), &refs, &ids, 2 * t, None)
            .expect("legacy readback step");
        assert_eq!(out_legacy.len(), t);
        assert_eq!(
            fake_get(&rt, "last_dtoh_bytes"),
            (t * backend.n_chunks * std::mem::size_of::<i32>()) as i64,
        );
        assert!(backend.host_partials_synced.get());
    }

    #[test]
    fn w88_wide_hip_graph_gate_and_kernel_counts() {
        let counts = hip_param_counts();
        for (k, expected) in [
            ("ferrite_w88_hc_pf2_prep_fp8_norm", 12usize),
            ("ferrite_w88_hc_down_inj_pf2_bal_folded", 10),
            ("ferrite_w88_moe_dotrun_gu_m128_split_bf16", 13),
            ("ferrite_w88_moe_dotrun_dn_m128_bf16_nt", 13),
            ("ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic", 14),
            ("ferrite_w88_hc_write_bf16_slots_scale_1cta_nt", 9),
            ("ferrite_w88_dense_i8_proj_bf16_t128", 8),
            ("ferrite_w88_dense_i8_proj_f32_t128", 8),
            ("ferrite_w88_dense_i8_rowscale_bf16_t128", 8),
            ("ferrite_w88_attn_qsa_pair_i8_lds", 13),
            ("ferrite_w88_gdn_wy_scan_c64_v4", 11),
            ("ferrite_w88_lm_head_reduce_topk64", 8),
        ] {
            assert_eq!(counts.get(k), Some(&expected), "{k} param count mismatch");
        }

        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let t = 256usize;
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            t,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        assert!(!backend.wide_hip_graph_enabled());
        let emb_row = vec![0x3C00u16; cfg.hidden_size];
        let refs = vec![emb_row.as_slice(); t];
        let ids = vec![7i64; t];
        let pos: Vec<u32> = (0..t as u32).collect();

        // Calls 1 & 2 at T=256 skip HIP graph capture when wide_hip_graph=false.
        for call in 1..=2 {
            fake_reset(&rt);
            backend
                .execute_exact_trunk_step_positions(
                    StepControlSlot::default(),
                    &refs,
                    &ids,
                    &pos,
                    None,
                )
                .unwrap();
            assert_eq!(fake_get(&rt, "begin_capture"), 0, "call {call} skips capture");
            assert_eq!(fake_get(&rt, "graph_launch"), 0, "call {call} skips replay");
        }

        // Enabling wide_hip_graph captures on next call (seen >= 2).
        backend.set_wide_hip_graph(true);
        assert!(backend.wide_hip_graph_enabled());
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs,
                &ids,
                &pos,
                None,
            )
            .unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
    }

    #[test]
    fn w89_dynamic_lm_head_flags_prewarm_and_in_graph_bcast() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.set_qsa_indexer(true);
        backend.enable_dflash2_spec().expect("spec enable");
        backend.set_spec_anchor_mode(false);

        // 1. prewarm_spec_verify_graphs captures trunk + restore graphs with 0 side effects.
        fake_reset(&rt);
        let n_cap = backend
            .prewarm_spec_verify_graphs(&[1, 4, 8], &[0, 2048, 8192])
            .expect("prewarm");
        // [2048, 8192] both map to bucket 4096 -> 2 distinct buckets * 3 widths = 6 graphs.
        assert_eq!(n_cap, 6, "4096-page bucket deduplicates 2048 and 8192");
        assert_eq!(backend.exact_graph_count(), 6);
        assert!(!backend.spec_anchor_mode, "spec_anchor_mode restored after prewarm");
        assert_eq!(backend.steps, 0, "prewarm must not advance step counter");
        assert_eq!(fake_get(&rt, "graph_launch"), 0, "prewarm does not execute graphs");

        // Re-running prewarm with identical inputs captures 0 new graphs.
        assert_eq!(
            backend
                .prewarm_spec_verify_graphs(&[1, 4, 8], &[0, 2048])
                .expect("idempotent prewarm"),
            0
        );

        // First live spec verify at T=8 (pos=2048 -> bucket 4096) is an immediate pure replay.
        backend.set_spec_anchor_mode(true);
        let emb_row: Vec<u16> = (0..cfg.hidden_size).map(|i| 0x3C00u16 | (i % 5) as u16).collect();
        let refs_8 = vec![emb_row.as_slice(); 8];
        let ids_8 = vec![7i64; 8];
        let pos_8: Vec<u32> = (2048..2056).collect();
        fake_reset(&rt);
        let _ = backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs_8,
                &ids_8,
                &pos_8,
                None,
            )
            .expect("prewarmed T=8 verify");
        assert_eq!(fake_get(&rt, "begin_capture"), 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "launch"), 0, "snapshot + hc_enter_bcast ride inside graph");

        // Prewarmed restore graph for width 8 replays on its very first partial accept.
        fake_reset(&rt);
        backend.restore_spec_state_seqs(&[3], 8).expect("prewarmed restore");
        assert_eq!(backend.spec_restore_replays(), 1);

        // 2. Dynamic lm_topk_gpu & lm_head_screened keep separate graphs without eviction.
        backend.set_lm_topk_gpu(false);
        backend.set_lm_head_screened(true);
        assert!(!backend.lm_topk_gpu_enabled());
        assert!(backend.lm_head_screened_enabled());
        assert_eq!(
            backend.exact_graph_count(),
            6,
            "toggling lm_topk_gpu / lm_head_screened must not clear cached graphs"
        );
        // Capture greedy + screened at T=8, bucket 4096 (seen=1 eager, seen=2 capture+replay).
        for call in 1..=2 {
            fake_reset(&rt);
            let _ = backend
                .execute_exact_trunk_step_positions(
                    StepControlSlot::default(),
                    &refs_8,
                    &ids_8,
                    &pos_8,
                    None,
                )
                .expect("greedy screened step");
            assert_eq!(
                fake_get(&rt, "last_dtoh_bytes"),
                (8 * std::mem::size_of::<i32>()) as i64,
                "call {call}: greedy screened uses 4 B/tok argmax D2H"
            );
        }
        assert_eq!(backend.exact_graph_count(), 7);

        // Alternating back to sampled + unscreened replays immediately with 0 recaptures.
        backend.set_lm_topk_gpu(true);
        backend.set_lm_head_screened(false);
        fake_reset(&rt);
        let _ = backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs_8,
                &ids_8,
                &pos_8,
                None,
            )
            .expect("back to sampled unscreened");
        assert_eq!(fake_get(&rt, "begin_capture"), 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "launch"), 0);
        assert_eq!(backend.exact_graph_count(), 7);
    }

    #[test]
    fn w90_trunk_kernels_geometry_arg_counts_and_event_pool() {
        let counts = hip_param_counts();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let t = 8usize;
        let (_scratch, bindings) = wave16_scratch_bindings(t);
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 30);
        let exact_scratch =
            ExactScratchLayout::carve_exact(&mut planner, &cfg, t).expect("exact carve");
        let spec = SpecSnapshots {
            gdn_state_snaps: 0x1_0000_0000,
            gdn_conv_snaps: 0x2_0000_0000,
            ple_conv_pre: 0x3_0000_0000,
            c_seqs: 1,
            conv_region: 0,
            ple_region: 0,
        };
        let ctx = ExactStepCtx {
            control_dev: 0x1000,
            arena_base: 0x7F00_0000_0000,
            batch_t: t,
            cfg: &cfg,
            gdn_n_v_heads: 32,
            n_seqs: 1,
            seq: 0,
            state_seq: 0,
            spec: Some(spec),
            spec_block: 0,
            pk_moe: false,
        };

        for k in [
            "ferrite_w90_router_scores_e32_bf16",
            "ferrite_w90_router_topk8_buildgrp_from_logits",
            "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap",
            "ferrite_w90_gdn_spec_restore_state_fp16snap",
            "ferrite_w90_hc_write_bf16_norm_read_fused_64cu",
            "ferrite_w90_hc_write_f32_norm_read_fused_64cu",
            "ferrite_w90_dense_i8_proj_bf16_wmma_t16",
            "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16",
        ] {
            assert_eq!(kernel_block_threads(k), 256, "{k} kernel_block_threads");
            assert_eq!(exact_kernel_block_threads(k), 256, "{k} exact_kernel_block_threads");
        }

        let cases = [
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_router_scores_e32_bf16",
                    phase: PlanPhase::ExactRouter,
                    layer: Some(0),
                },
                [8, 8, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_router_topk8_buildgrp_from_logits",
                    phase: PlanPhase::ExactMoeBuildGroups,
                    layer: Some(0),
                },
                [1, 1, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap",
                    phase: PlanPhase::ExactGdnRecurrent,
                    layer: Some(1),
                },
                [32, 1, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_hc_write_bf16_norm_read_fused_64cu",
                    phase: PlanPhase::ExactHcWriteAndGroupedRmsnorm,
                    layer: Some(0),
                },
                [64, 1, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_hc_write_f32_norm_read_fused_64cu",
                    phase: PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                    layer: Some(2),
                },
                [64, 1, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_dense_i8_proj_bf16_wmma_t16",
                    phase: PlanPhase::ExactGdnOutProj,
                    layer: Some(0),
                },
                [128, 1, 1],
            ),
            (
                KernelStep {
                    ordinal: 0,
                    kernel: "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16",
                    phase: PlanPhase::ExactQsaKProj,
                    layer: Some(3),
                },
                [32, 2, 1],
            ),
        ];
        for (step, expected_grid) in cases {
            let (grid, block, lds) = exact_dispatch_geometry(&step, t, 32, &off, 1);
            assert_eq!(grid, expected_grid, "{} grid", step.kernel);
            assert_eq!(block, [256, 1, 1], "{} block", step.kernel);
            assert_eq!(lds, 0, "{} lds", step.kernel);

            let mut args = KernelArgs::new();
            let argc = pack_exact_args(&mut args, &step, &ctx, &exact_scratch, &bindings, &off, 0);
            let hip_argc = *counts
                .get(step.kernel)
                .unwrap_or_else(|| panic!("{}: missing .hip signature", step.kernel));
            assert_eq!(argc, hip_argc, "{} arg count", step.kernel);

            if step.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap" {
                let raw = args.as_param_ptrs();
                let snap_ptr = unsafe { raw[25].cast::<u64>().read_unaligned() };
                // layer 1 -> gdn_idx = 1; state_stride_el = 32 * 128 * 128 = 524_288; * 2 bytes = 1 MiB.
                assert_eq!(snap_ptr, spec.gdn_state_snaps + 524_288 * 2);
            }
        }

        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake table");
        let upload = synthetic_w5_plan();
        let backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt, kernels, 1 << 30, &cfg, 8, 1, &upload, None,
        )
        .expect("fake exact backend");
        assert_eq!(backend.fork_events.len(), 64);
        assert_eq!(backend.join_events.len(), 64);
    }

    #[test]
    fn w91a_qsa_sel_identity_cache_and_invalidation() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            16,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.set_qsa_indexer(true);
        assert_eq!(backend.qsa_sel_identity_rows, 0);

        // 1. First short call (T=4, max_pos < 2048) caches 16 identity rows once.
        fake_reset(&rt);
        backend.qsa_upload_planes(&[0, 1, 2, 3]).unwrap();
        assert_eq!(backend.qsa_sel_identity_rows, 16);
        assert_eq!(
            fake_get(&rt, "htod"),
            4,
            "first short step uploads pos, s2p, qsa_sel(16 rows), nsel"
        );
        let sel_dev = backend
            .arena
            .slice_device_ptr(&backend.exact_scratch.as_ref().unwrap().qsa_selected_pages);
        let sel_words = unsafe {
            std::slice::from_raw_parts(sel_dev as *const i32, 16 * EXACT_QSA_SELECTED_STRIDE)
        };
        for r in 0..16 {
            let row = &sel_words[r * EXACT_QSA_SELECTED_STRIDE..(r + 1) * EXACT_QSA_SELECTED_STRIDE];
            assert!(
                row.iter().enumerate().all(|(j, &v)| v == j as i32),
                "cached identity row {r} must be [0..512]"
            );
        }

        // 2. Subsequent short calls (T=8) skip both the CPU sel fill and qsa_sel H2D.
        fake_reset(&rt);
        backend
            .qsa_upload_planes(&[4, 5, 6, 7, 8, 9, 10, 11])
            .unwrap();
        assert_eq!(backend.qsa_sel_identity_rows, 16);
        assert_eq!(fake_get(&rt, "htod"), 3, "skip qsa_sel H2D on short step");
        assert_eq!(
            fake_get(&rt, "last_htod_bytes"),
            (8 * std::mem::size_of::<u32>()) as i64
        );

        // 3. reset_all_decode_state does not touch qsa_sel_i32, so cache stays valid.
        backend.reset_all_decode_state(1).unwrap();
        assert_eq!(backend.qsa_sel_identity_rows, 16);
        fake_reset(&rt);
        backend
            .qsa_upload_planes(&[100, 101, 102, 103, 104, 105, 106, 107])
            .unwrap();
        assert_eq!(fake_get(&rt, "htod"), 3);

        // 4. Prewarm capture does not clobber cached identity rows.
        backend.enable_dflash2_spec().expect("spec enable");
        backend
            .prewarm_spec_verify_graphs(&[8], &[0, 2048])
            .expect("prewarm");
        assert_eq!(backend.qsa_sel_identity_rows, 16);

        // 5. Long step with qsa_indexer (max_pos >= 2048, bucket > 0) invalidates cache.
        let emb_row = vec![0x3C00u16; cfg.hidden_size];
        let refs_8 = vec![emb_row.as_slice(); 8];
        let ids_8 = vec![7i64; 8];
        let long_pos: Vec<u32> = (2048..2056).collect();
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs_8,
                &ids_8,
                &long_pos,
                None,
            )
            .expect("long step");
        assert_eq!(backend.qsa_sel_identity_rows, 0);
        assert!(backend.qsa_score_bucket > 0);

        // 6. Next short step after bucket > 0 re-uploads the identity table once, then skips again.
        fake_reset(&rt);
        backend.qsa_upload_planes(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(backend.qsa_sel_identity_rows, 16);
        assert_eq!(fake_get(&rt, "htod"), 4);

        fake_reset(&rt);
        backend
            .qsa_upload_planes(&[8, 9, 10, 11, 12, 13, 14, 15])
            .unwrap();
        assert_eq!(backend.qsa_sel_identity_rows, 16);
        assert_eq!(fake_get(&rt, "htod"), 3);

        // 7. execute_exact_trunk_step_with_embeddings reuses host_positions_scratch (single QSA upload).
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_with_embeddings(
                StepControlSlot::default(),
                &refs_8,
                &ids_8,
                16,
                None,
            )
            .expect("start_pos wrapper step");
        // Single QSA upload (3 H2Ds) + embed (1) + ctrl (1) = 5 H2Ds (would be 8 if duplicated).
        assert_eq!(fake_get(&rt, "htod"), 5);
        assert!(backend.host_positions_scratch.capacity() >= 8);
    }

    #[test]
    fn w91_trunk_kernels_geometry_and_arg_counts() {
        let counts = hip_param_counts();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let off = exact_offsets(&cfg, 32);
        let (_scratch, bindings) = wave16_scratch_bindings(16);
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 30);
        let exact_scratch =
            ExactScratchLayout::carve_exact(&mut planner, &cfg, 16).expect("exact carve");
        assert!(
            exact_scratch.qkv_bf16.byte_len >= 16 * (MOE_INTER_DIM_EXACT as usize) * 4,
            "qkv_bf16 must hold [16, 512] f32 mid_f32 (32 KiB) for w91 shexp"
        );

        let block_cases = [
            ("ferrite_w91_shexp_gate_up_silu_wmma_t16", 256u32, true),
            ("ferrite_w91_shexp_fwht_down_f32_wmma_t16", 128u32, true),
            ("ferrite_w91_dense_bf16_proj_wmma_t16", 256u32, true),
            ("ferrite_w91_router_topk8_wmma_fused_buildgrp", 256u32, false),
        ];
        for (k, expected_block, expected_batched) in block_cases {
            assert_eq!(kernel_block_threads(k), expected_block, "{k} kernel_block_threads");
            assert_eq!(
                exact_kernel_block_threads(k),
                expected_block,
                "{k} exact_kernel_block_threads"
            );
            assert_eq!(is_batched_dense_kernel(k), expected_batched, "{k} is_batched_dense_kernel");
        }

        let arena_base = 0x7F00_0000_0000u64;
        for t in [4usize, 8, 16] {
            let ctx = ExactStepCtx {
                control_dev: 0x1000,
                arena_base,
                batch_t: t,
                cfg: &cfg,
                gdn_n_v_heads: 32,
                n_seqs: 1,
                seq: 0,
                state_seq: 0,
                spec: None,
                spec_block: 0,
                pk_moe: false,
            };
            let cases = [
                (
                    KernelStep {
                        ordinal: 0,
                        kernel: "ferrite_w91_shexp_gate_up_silu_wmma_t16",
                        phase: PlanPhase::ExactShexpGateUp,
                        layer: Some(0),
                    },
                    [64, 1, 1],
                    [256, 1, 1],
                    11usize,
                ),
                (
                    KernelStep {
                        ordinal: 0,
                        kernel: "ferrite_w91_shexp_fwht_down_f32_wmma_t16",
                        phase: PlanPhase::ExactShexpDown,
                        layer: Some(0),
                    },
                    [128, 1, 1],
                    [128, 1, 1],
                    7usize,
                ),
                (
                    KernelStep {
                        ordinal: 0,
                        kernel: "ferrite_w91_dense_bf16_proj_wmma_t16",
                        phase: PlanPhase::ExactGdnAbProj,
                        layer: Some(0),
                    },
                    [4, 1, 1],
                    [256, 1, 1],
                    6usize,
                ),
                (
                    KernelStep {
                        ordinal: 0,
                        kernel: "ferrite_w91_router_topk8_wmma_fused_buildgrp",
                        phase: PlanPhase::ExactRouter,
                        layer: Some(0),
                    },
                    [32, 1, 1],
                    [256, 1, 1],
                    14usize,
                ),
            ];
            let mut shexp_gu_mid_ptr = 0u64;
            let mut shexp_dn_mid_ptr = 0u64;
            for (step, expected_grid, expected_block, expected_argc) in cases {
                let (grid, block, lds) = exact_dispatch_geometry(&step, t, 32, &off, 1);
                assert_eq!(grid, expected_grid, "T={t}: {} grid", step.kernel);
                assert_eq!(block, expected_block, "T={t}: {} block", step.kernel);
                assert_eq!(lds, 0, "T={t}: {} lds", step.kernel);

                let mut args = KernelArgs::new();
                let argc = pack_exact_args(&mut args, &step, &ctx, &exact_scratch, &bindings, &off, 0);
                let hip_argc = *counts
                    .get(step.kernel)
                    .unwrap_or_else(|| panic!("{}: missing .hip signature", step.kernel));
                assert_eq!(hip_argc, expected_argc, "{} .hip param count", step.kernel);
                assert_eq!(argc, hip_argc, "T={t}: {} packed arg count", step.kernel);

                let raw = args.as_param_ptrs();
                match step.kernel {
                    "ferrite_w91_shexp_gate_up_silu_wmma_t16" => {
                        shexp_gu_mid_ptr = unsafe { raw[7].cast::<u64>().read_unaligned() };
                        assert_eq!(
                            shexp_gu_mid_ptr,
                            arena_base + exact_scratch.qkv_bf16.byte_offset as u64
                        );
                        assert_eq!(args.at_u32(10), t as u32);
                    }
                    "ferrite_w91_shexp_fwht_down_f32_wmma_t16" => {
                        shexp_dn_mid_ptr = unsafe { raw[0].cast::<u64>().read_unaligned() };
                        assert_eq!(args.at_u32(6), t as u32);
                    }
                    "ferrite_w91_dense_bf16_proj_wmma_t16" => {
                        assert_eq!(args.at_u32(5), t as u32);
                    }
                    "ferrite_w91_router_topk8_wmma_fused_buildgrp" => {
                        assert_eq!(
                            unsafe { raw[2].cast::<u64>().read_unaligned() },
                            arena_base + exact_scratch.moe_slot_f32.byte_offset as u64
                        );
                        assert_eq!(
                            unsafe { raw[10].cast::<u64>().read_unaligned() },
                            arena_base + exact_scratch.moe_barrier.byte_offset as u64
                        );
                        assert_eq!(args.at_u32(12), t as u32);
                        assert_eq!(args.at_u32(13), exact_moe_max_groups(t as c_uint));
                    }
                    _ => unreachable!(),
                }
            }
            assert_eq!(shexp_gu_mid_ptr, shexp_dn_mid_ptr, "T={t}: shexp mid_f32 mismatch");
        }
    }

    #[test]
    fn w92_ple_host_pinned_prestage_and_topk_into() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");

        // 1. host_ple_e_mut_slice bounds & PleSeam::GpuHostPinned H2D size.
        let too_many = backend.host_ple_e.bytes() / 2 + 1;
        assert!(backend.host_ple_e_mut_slice(too_many).is_err());
        let words = 4 * ple_exact::PLE_EMBED_DIM;
        {
            let slice = backend.host_ple_e_mut_slice(words).expect("valid slice");
            slice.fill(0x3C00);
        }

        let emb_row: Vec<u16> = vec![0x3C00u16; cfg.hidden_size];
        let refs_4 = vec![emb_row.as_slice(); 4];
        let ids_4 = vec![10i64, 11, 12, 13];
        let pos_4 = vec![20u32, 21, 22, 23];

        // Baseline without prestage: counts H2D calls.
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs_4,
                &ids_4,
                &pos_4,
                Some(PleSeam::GpuHostPinned),
            )
            .expect("pinned ple step");
        let baseline_htod = fake_get(&rt, "htod");

        // With prestage: prestage queues QSA planes + ctrl, then execute skips those H2Ds.
        fake_reset(&rt);
        backend
            .prestage_step_inputs(StepControlSlot::default(), &pos_4, true)
            .expect("prestage");
        let prestage_htod = fake_get(&rt, "htod");
        assert!(prestage_htod >= 3, "prestage queues QSA + ctrl H2Ds");
        fake_reset(&rt);
        backend
            .execute_exact_trunk_step_positions(
                StepControlSlot::default(),
                &refs_4,
                &ids_4,
                &pos_4,
                Some(PleSeam::GpuHostPinned),
            )
            .expect("prestaged step");
        let skipped_htod = fake_get(&rt, "htod");
        assert!(
            skipped_htod < baseline_htod,
            "prestaged step skips redundant QSA/ctrl H2Ds ({skipped_htod} < {baseline_htod})"
        );
        assert!(backend.prestaged_qsa_ctrl.is_none(), "prestage consumed");

        // Invalidated by restore_spec_state_seqs.
        backend
            .prestage_step_inputs(StepControlSlot::default(), &pos_4, true)
            .expect("prestage 2");
        assert!(backend.prestaged_qsa_ctrl.is_some());
        backend.restore_spec_state_seqs(&[2], 4).expect("restore invalidates prestage");
        assert!(backend.prestaged_qsa_ctrl.is_none());

        // 2. lm_head_topk_from_last_step_into matches lm_head_topk_from_last_step without realloc.
        backend.host_topk_synced.set(true);
        backend.last_lm_batch_t = 1;
        unsafe {
            let lptr = backend.host_topk_logits.as_mut_ptr().cast::<f32>();
            let iptr = backend.host_topk_ids.as_mut_ptr().cast::<i32>();
            for r in 0..8 {
                *lptr.add(r) = 10.0 - r as f32;
                *iptr.add(r) = (100 + r) as i32;
            }
        }
        let expected = backend.lm_head_topk_from_last_step(0, 8);
        let mut out = Vec::with_capacity(16);
        let cap_before = out.capacity();
        let ptr_before = out.as_ptr();
        backend.lm_head_topk_from_last_step_into(0, 8, &mut out);
        assert_eq!(out, expected);
        assert_eq!(out.capacity(), cap_before);
        assert_eq!(out.as_ptr(), ptr_before);
    }

    #[test]
    fn w92_spec_ingest_overlap_splits_graphs_and_fires_tap_hook() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            8,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        backend.enable_dflash2_spec().expect("spec enable");
        assert!(!backend.spec_ingest_overlap_enabled(), "opt-in defaults false");
        assert!(backend.ingest_done_event_handle().is_some());
        backend.set_spec_ingest_overlap(true);
        assert!(backend.spec_ingest_overlap_enabled());

        let emb_row: Vec<u16> = vec![0x3C00u16; cfg.hidden_size];
        let refs_4 = vec![emb_row.as_slice(); 4];
        let ids_4 = vec![1i64, 2, 3, 4];
        let pos_4 = vec![0u32, 1, 2, 3];

        // Call 1 (eager split) + Call 2 (captures g_pre & g_post) + Call 3 (replays both).
        let mut hook_calls = 0usize;
        for call in 1..=3 {
            fake_reset(&rt);
            let mut saw_hook = false;
            let mut hook = |aux_h: *mut std::ffi::c_void, tap_h: *mut std::ffi::c_void| {
                assert!(!aux_h.is_null());
                assert!(!tap_h.is_null());
                saw_hook = true;
                hook_calls += 1;
                Ok(())
            };
            backend
                .execute_exact_trunk_step_positions_with_tap_hook(
                    StepControlSlot::default(),
                    &refs_4,
                    &ids_4,
                    &pos_4,
                    None,
                    Some(&mut hook),
                )
                .expect("split ingest step");
            assert!(saw_hook, "call {call} must fire on_taps_ready");
            match call {
                1 => {
                    assert_eq!(fake_get(&rt, "begin_capture"), 0);
                    assert_eq!(fake_get(&rt, "event_record"), 1, "tap_ready outside graph");
                    assert_eq!(fake_get(&rt, "stream_wait_event"), 0, "no fork/join events");
                }
                2 => {
                    assert_eq!(fake_get(&rt, "begin_capture"), 2, "captures g_pre + g_post");
                    assert_eq!(fake_get(&rt, "instantiate"), 2);
                    assert_eq!(fake_get(&rt, "graph_launch"), 2, "launches g_pre + g_post");
                    assert_eq!(fake_get(&rt, "event_record"), 1, "tap_ready outside graphs");
                    assert_eq!(fake_get(&rt, "stream_wait_event"), 0, "0 multi-stream graph events");
                    assert_eq!(backend.exact_split_graphs.len(), 1);
                }
                3 => {
                    assert_eq!(fake_get(&rt, "begin_capture"), 0);
                    assert_eq!(fake_get(&rt, "graph_launch"), 2, "replays g_pre + g_post");
                    assert_eq!(fake_get(&rt, "event_record"), 1);
                    assert_eq!(fake_get(&rt, "stream_wait_event"), 0);
                }
                _ => unreachable!(),
            }
        }
        assert_eq!(hook_calls, 3);
        backend.set_w92_qsa_idx(false);
        assert!(
            backend.exact_split_graphs.is_empty(),
            "w92 setter invalidates exact_split_graphs"
        );
    }

    #[test]
    fn w92_kernels_geometry_param_counts_and_aql_concurrency() {
        let counts = hip_param_counts();
        let w92_kernels = [
            ("ferrite_w92_qsa_score_pages_bf16_wmma_lds_q", 128u32, 7usize),
            ("ferrite_w92_qsa_score_pages_bf16_wmma_m64", 128u32, 7usize),
            ("ferrite_w92_qsa_select_chunk_top512", 1024u32, 8usize),
            ("ferrite_w92_qsa_select_merge_top512", 256u32, 7usize),
            ("ferrite_w92_qsa_select_wide_sampled", 1024u32, 5usize),
            ("ferrite_w92_usel_build_g16", 256u32, 11usize),
            ("ferrite_w92_attn_usel_gqa8_i8", 256u32, 16usize),
            ("ferrite_w92_attn_usel_fallback_pair_i8", 32u32, 14usize),
            ("ferrite_w92_pk_moe_u4_lowt", 128u32, 23usize),
            ("ferrite_w92_moe_dotrun_gate_up", 128u32, 13usize),
            ("ferrite_w92_moe_dotrun_down", 128u32, 14usize),
        ];
        for (name, blk, argc) in w92_kernels {
            assert_eq!(kernel_block_threads(name), blk, "{name} kernel_block_threads");
            assert_eq!(
                exact_kernel_block_threads(name),
                blk,
                "{name} exact_kernel_block_threads"
            );
            let hip_argc = *counts
                .get(name)
                .unwrap_or_else(|| panic!("{name}: missing .hip signature"));
            assert_eq!(hip_argc, argc, "{name} .hip param count");
        }

        // Verify AqlStepRecorder + apply_aql_concurrency for QSA indexer + FFN + GDN + PLE.
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            1 << 30,
            &cfg,
            128,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");

        assert!(!backend.aql_tape_enabled());
        assert_eq!(backend.exact_aql_tape_replays(), 0);
        assert!(backend.w92_qsa_idx_enabled());
        assert!(!backend.w92_qsa_usel_enabled());
        assert!(!backend.w92_pk_moe_lowt_enabled());
        assert!(!backend.w92_moe_prefetch_enabled());

        backend.set_qsa_indexer(true);
        backend.set_w92_qsa_idx(true);
        backend.set_w92_moe_prefetch(true);
        backend.qsa_score_bucket = 16384; // > 8192 so chunk+merge top512 fires at T=8
        {
            let exact = backend.exact_scratch.as_mut().unwrap();
            assert_eq!(
                exact.qsa_sel_scratch.byte_len, 524_800,
                "default 256-page carve keeps 524,800 B qsa_sel_scratch"
            );
            exact.qsa_pages = 16384;
            exact.qsa_idx_scores_f32.byte_len = 40 * 1024 * 1024;
        }

        let recorded = backend
            .record_exact_steps_for_aql(8, true, true, false)
            .expect("record AQL steps");
        // Suite 19A triage: baseline score_pages + wide_sampled across all win_t >= 1.
        assert!(recorded
            .iter()
            .any(|s| s.kernel == "ferrite_qsa_score_pages_bf16_wmma"));
        assert!(!recorded
            .iter()
            .any(|s| s.kernel == "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"));
        assert!(recorded
            .iter()
            .any(|s| s.kernel == "ferrite_w92_qsa_select_wide_sampled"));
        assert!(!recorded
            .iter()
            .any(|s| s.kernel == "ferrite_w92_qsa_select_chunk_top512"));
        assert!(recorded
            .iter()
            .any(|s| s.kernel == "ferrite_w92_moe_dotrun_gate_up"));
        assert!(recorded
            .iter()
            .any(|s| s.kernel == "ferrite_w92_moe_dotrun_down"));

        // Verify FFN concurrency (B=0 ShexpGateUp & ShexpDown), GDN (B=0 InProj/AbProj), QSA (B=0 K/V/qk_proj/QkNormRopeKv), PLE (B=0 Quant/Value).
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactShexpGateUp && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactShexpDown && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactGdnAbProj && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactQsaKProj && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactQsaQkNormRopeKv && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactPleQuant && !s.barrier));
        assert!(recorded
            .iter()
            .any(|s| s.phase == PlanPhase::ExactPleValueProj && !s.barrier));

        // Verify QSA prefill (T=64 and T=128) keeps baseline score_pages + wide_sampled,
        // and T=1..3 / T=32..128 AQL recording keeps ExactGdnConv and ExactQsaAttn serialized.
        for &w in &[1usize, 3, 32, 64, 128] {
            let w_rec = backend
                .record_exact_steps_for_aql(w, w >= 4, w <= 8, false)
                .expect("record AQL steps across T=1..128");
            assert!(
                w_rec
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactGdnConv)
                    .all(|s| s.barrier),
                "T={w}: ExactGdnConv must remain serialized (barrier=true)"
            );
            assert!(
                w_rec
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactQsaAttn && s.kernel != "ferrite_qsa_qk_proj_bf16_wmma" && s.kernel != "ferrite_w83_qsa_qk_proj_bf16_wmma_t64")
                    .all(|s| s.barrier),
                "T={w}: QSA score/select/attn must remain serialized (barrier=true)"
            );
            assert!(
                !w_rec.iter().any(|s| matches!(
                    s.kernel,
                    "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"
                        | "ferrite_w92_qsa_score_pages_bf16_wmma_m64"
                )),
                "T={w}: retired w92 score kernels must never emit"
            );
        }

        // Verify QSA prefill (T=64) emits USEL kernels + baseline score_pages + wide_sampled when enabled, and pk_moe_lowt at T=8.
        backend.set_w92_qsa_usel(true);
        let prefill_rec = backend
            .record_exact_steps_for_aql(64, true, false, false)
            .expect("record prefill AQL steps");
        assert!(prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_qsa_score_pages_bf16_wmma"));
        assert!(!prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_w92_qsa_score_pages_bf16_wmma_m64"));
        assert!(prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_w92_qsa_select_wide_sampled"));
        assert!(prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_w92_usel_build_g16"));
        assert!(prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_w92_attn_usel_gqa8_i8"));
        assert!(prefill_rec
            .iter()
            .any(|s| s.kernel == "ferrite_w92_attn_usel_fallback_pair_i8"));

        backend.set_w92_pk_moe_lowt(true);
        let pk_rec = backend
            .record_exact_steps_for_aql(8, true, true, false)
            .expect("record pk_moe_lowt AQL steps");
        assert!(pk_rec.iter().any(|s| s.kernel == "ferrite_w92_pk_moe_u4_lowt"));
        assert!(
            pk_rec
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactRouter)
                .all(|s| s.barrier),
            "pk_moe steps remain serialized"
        );
    }

    #[test]
    fn w97_paged_qsa_kernel_tables_indexer_and_graph_key_invariance() {
        let counts = hip_param_counts();
        let expected_blocks: [(&str, u32, usize); 13] = [
            ("ferrite_w97_spec_restore_ple_slots", 256, 9),
            ("ferrite_w97_ple_conv_inject_bf16_spec_batched", 256, 9),
            ("ferrite_w97_qsa_index_bkey_update_paged_bf16", 128, 14),
            ("ferrite_w97_qsa_score_pages_paged_bf16_wmma", 128, 10),
            ("ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q", 128, 10),
            ("ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64", 128, 10),
            ("ferrite_w97_attn_qsa_exact_i8_paged", 32, 16),
            ("ferrite_w97_attn_qsa_splitkv4_i8_paged", 128, 16),
            ("ferrite_w97_attn_qsa_pair_splitkv_i8_paged", 128, 17),
            ("ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged", 128, 15),
            ("ferrite_w97_attn_qsa_pair_i8_lds_paged", 32, 16),
            ("ferrite_w97_attn_usel_gqa8_i8_paged", 256, 19),
            ("ferrite_w97_attn_usel_fallback_pair_i8_paged", 32, 17),
        ];
        for (name, threads, argc) in expected_blocks {
            assert_eq!(
                kernel_block_threads(name),
                threads,
                "kernel_block_threads mismatch for {name}"
            );
            assert_eq!(
                exact_kernel_block_threads(name),
                threads,
                "exact_kernel_block_threads mismatch for {name}"
            );
            let hip_argc = *counts
                .get(name)
                .unwrap_or_else(|| panic!("{name}: missing .hip signature"));
            assert_eq!(hip_argc, argc, "{name} .hip param count mismatch");
        }

        // All 4 paged QSA indexer kernels must classify as QSA indexer kernels
        // so `apply_aql_concurrency` overlaps QK-norm/KV-store with them.
        for name in [
            "ferrite_w97_qsa_index_bkey_update_paged_bf16",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64",
        ] {
            assert!(
                is_qsa_indexer_kernel(name),
                "{name} must be recognized by is_qsa_indexer_kernel"
            );
        }
        for name in [
            "ferrite_w97_attn_qsa_exact_i8_paged",
            "ferrite_w97_attn_qsa_pair_splitkv_i8_paged",
            "ferrite_w97_ple_conv_inject_bf16_spec_batched",
        ] {
            assert!(
                !is_qsa_indexer_kernel(name),
                "{name} must not classify as an indexer kernel"
            );
        }

        // StepControlSlot slot-map packing + graph-key slot-invariance.
        let flags = StepControlSlot::pack_slot_map(&[3, 1, 0, 2]);
        assert_eq!(StepControlSlot::decode_slot_id(flags, 0), 3);
        assert_eq!(StepControlSlot::decode_slot_id(flags, 1), 1);
        assert_eq!(StepControlSlot::decode_slot_id(flags, 2), 0);
        assert_eq!(StepControlSlot::decode_slot_id(flags, 3), 2);

        // In paged spec-anchor mode, graph key seq_slot collapses to 0 across all active slots.
        for slot in 0..4u32 {
            assert_eq!(exact_graph_key_seq_slot(true, true, slot, slot), 0);
            // In paged prefill mode (!spec_anchor), graph key keeps active_slot0.
            assert_eq!(exact_graph_key_seq_slot(true, false, slot, 0), slot);
            // In legacy mode, graph key keeps seq_slot verbatim.
            assert_eq!(exact_graph_key_seq_slot(false, true, 0, slot), slot);
            assert_eq!(exact_graph_key_seq_slot(false, false, 0, slot), slot);
        }
    }

    #[test]
    fn w97_coalescing_helpers_handle_runs_duplicates_and_order() {
        assert!(coalesce_contiguous_indices(&mut []).is_empty());
        assert_eq!(coalesce_contiguous_indices(&mut [7]), vec![(7, 1)]);
        assert_eq!(
            coalesce_contiguous_indices(&mut [10, 4, 5, 11, 5, 9, 2, 12]),
            vec![(2, 1), (4, 2), (9, 4)]
        );

        assert!(coalesce_physical_page_runs(&[]).is_empty());
        assert_eq!(coalesce_physical_page_runs(&[42]), vec![(42, 1, 0)]);
        // Non-monotonic physical pages preserve logical backup offsets while
        // coalescing strictly ascending contiguous runs.
        assert_eq!(
            coalesce_physical_page_runs(&[10, 11, 12, 5, 6, 9, 2, 3]),
            vec![(10, 3, 0), (5, 2, 3), (9, 1, 5), (2, 2, 6)]
        );
    }

    #[test]
    fn w97_paged_backend_aql_spec_lifecycle_and_topk32() {
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        fake_reset(&rt);
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact_paged(
            rt.clone(),
            kernels,
            1usize << 30,
            &cfg,
            64,
            4,
            256,
            &upload,
            None,
        )
        .expect("fake paged exact backend must build");

        assert!(backend.is_paged_qsa());
        assert_eq!(backend.qsa_pool_pages(), 256);
        assert_eq!(backend.active_slots(), &[0]);
        assert!(backend.exact_scratch().as_ref().unwrap().shared_qsa_pool);

        // Slot validation rejects empty, > 4, OOB, and duplicate slots.
        assert!(backend.set_active_slots(&[]).is_err());
        assert!(backend.set_active_slots(&[0, 1, 2, 3, 4]).is_err());
        assert!(backend.set_active_slots(&[4]).is_err());
        assert!(backend.set_active_slots(&[1, 2, 1]).is_err());

        // Enable DFlash2 spec and verify FP16 spec_buf sizing (~50% of FP32 at C=4).
        backend.enable_dflash2_spec().expect("enable_dflash2_spec");
        let spec_bytes = backend.spec_buf.as_ref().unwrap().bytes();
        let n_gdn = (0..cfg.n_layers).filter(|l| l % 4 != 3).count() as u64;
        let state_el = backend.gdn_n_v_heads as u64 * 128 * 128;
        let fp32_snaps_bytes = (4u64 * (DF_BLOCK as u64 - 1) * n_gdn * state_el * 4) as usize;
        if crate::forward_plan::w90_gdn_fp16snap_default() {
            assert!(
                spec_bytes < fp32_snaps_bytes * 6 / 10,
                "FP16 spec_buf ({spec_bytes} B) must be ~50% smaller than FP32 snaps ({fp32_snaps_bytes} B)"
            );
        }

        // Page-table upload/update validation and unmapped-page rejection in qsa_upload_planes.
        assert!(backend.upload_page_table_slot(4, &[0]).is_err());
        assert!(backend.upload_page_table_slot(0, &[256]).is_err());
        assert!(backend.update_page_table_entries(0, &[(0, 5), (999, 1)]).is_err());
        assert_eq!(
            backend.host_page_tables[0][0],
            u32::MAX,
            "atomic validation must not partially mutate host_page_tables on error"
        );
        backend.set_active_slots(&[2]).expect("slot 2 active");
        assert!(
            backend.qsa_upload_planes(&[0, 1, 2, 3]).is_err(),
            "unmapped page must fail cleanly in paged_qsa_mode"
        );
        backend
            .upload_page_table_slot(2, &[10, 11, 12])
            .expect("upload slot 2 pt");
        backend
            .update_page_table_entries(2, &[(4, 20), (3, 19), (6, 22)])
            .expect("incremental pt update");
        assert_eq!(backend.host_page_tables[2][0], 10);
        assert_eq!(backend.host_page_tables[2][3], 19);
        assert_eq!(backend.host_page_tables[2][4], 20);
        assert_eq!(backend.host_page_tables[2][6], 22);
        backend
            .qsa_upload_planes(&[0, 1, 2, 3, 12, 13, 16, 17])
            .expect("mapped pages upload cleanly");

        // Record AQL steps for C=1 on slot 2 (T=8, spec_anchor=true, bucket=4096).
        backend.set_qsa_indexer(true);
        backend.set_spec_anchor_mode(true);
        backend.qsa_score_bucket = 4096;
        {
            let exact = backend.exact_scratch.as_mut().unwrap();
            exact.qsa_pages = 4096;
            exact.qsa_idx_scores_f32.byte_len = 40 * 1024 * 1024;
        }
        let rec_c1 = backend
            .record_exact_steps_for_aql(8, true, true, false)
            .expect("record C=1 slot-2 paged AQL steps");
        assert!(
            !rec_c1.iter().any(|s| s.kernel == "ferrite_dflash_copy_bf16"),
            "paged mode must skip separate pre-step PLE D2D snapshot"
        );
        let ple_c1 = rec_c1
            .iter()
            .find(|s| s.phase == PlanPhase::ExactPleConvInject)
            .expect("PLE step");
        assert_eq!(ple_c1.kernel, "ferrite_w97_ple_conv_inject_bf16_spec_batched");
        assert_eq!(ple_c1.grid, [1, 32, 1]);
        assert_eq!(ple_c1.block, [256, 1, 1]);
        assert_eq!(ple_c1.args.count(), 9);
        assert!(rec_c1.iter().any(|s| s.kernel == "ferrite_w97_qsa_index_bkey_update_paged_bf16" && s.args.count() == 14));
        assert!(rec_c1.iter().any(|s| s.kernel == "ferrite_w97_qsa_score_pages_paged_bf16_wmma" && s.args.count() == 10));
        assert!(rec_c1.iter().any(|s| s.kernel == "ferrite_w97_attn_qsa_pair_splitkv_i8_paged" && s.grid == [2, 1, 8] && s.block == [128, 1, 1] && s.args.count() == 17));
        assert!(rec_c1.iter().any(|s| s.phase == PlanPhase::ExactQsaQkNormRopeKv && !s.barrier));
        assert!(!rec_c1.iter().any(|s| s.kernel.ends_with("_multiseq")));

        // Record AQL steps for C=4 active_slots=[3, 1, 0, 2] at T=32 (block_len=8):
        // verify batched paged PLE, GDN, indexer, pair split-KV, and LM-head top-64 at T=32!
        backend
            .set_active_slots(&[3, 1, 0, 2])
            .expect("set 4 active slots");
        assert_eq!(backend.active_slots(), &[3, 1, 0, 2]);
        let rec_c4 = backend
            .record_exact_steps_for_aql(32, true, true, false)
            .expect("record C=4 T=32 paged AQL steps");
        let ple_c4 = rec_c4
            .iter()
            .find(|s| s.phase == PlanPhase::ExactPleConvInject)
            .expect("PLE step C=4");
        assert_eq!(ple_c4.kernel, "ferrite_w97_ple_conv_inject_bf16_spec_batched");
        assert_eq!(ple_c4.grid, [1, 32, 4]);
        let gdn_c4 = rec_c4
            .iter()
            .find(|s| s.phase == PlanPhase::ExactGdnRecurrent)
            .expect("GDN step C=4");
        assert_eq!(gdn_c4.grid[2], 4);
        assert_eq!(gdn_c4.args.count(), 29);
        assert!(rec_c4.iter().any(|s| {
            s.kernel == "ferrite_qknorm_rope_kv_store_exact_i8"
                && s.grid == [32, QSA_NORM_TASKS as u32, 1]
                && !s.barrier
        }));
        assert!(rec_c4.iter().any(|s| {
            s.kernel == "ferrite_w97_qsa_index_bkey_update_paged_bf16" && s.grid == [1, 4, 1]
        }));
        assert!(rec_c4.iter().any(|s| {
            s.kernel == "ferrite_w97_qsa_score_pages_paged_bf16_wmma" && s.grid[2] == 4
        }));
        assert!(rec_c4.iter().any(|s| {
            s.kernel == "ferrite_w97_attn_qsa_pair_splitkv_i8_paged"
                && s.grid == [2, 4, 4]
                && s.block == [128, 1, 1]
                && s.args.count() == 17
        }));
        assert!(rec_c4.iter().any(|s| {
            s.kernel == "ferrite_w88_lm_head_reduce_topk64" && s.grid == [32, 1, 1]
        }));

        // Verify USEL paged prefill at C=1, T=64, spec_anchor=false.
        backend.set_active_slots(&[2]).expect("slot 2 prefill");
        backend.set_spec_anchor_mode(false);
        backend.set_w92_qsa_usel(true);
        let rec_usel = backend
            .record_exact_steps_for_aql(64, true, false, false)
            .expect("record C=1 T=64 paged USEL prefill");
        assert!(rec_usel.iter().any(|s| s.kernel == "ferrite_ple_conv_inject_bf16"));
        assert!(rec_usel.iter().any(|s| s.kernel == "ferrite_w97_attn_usel_gqa8_i8_paged" && s.block == [256, 1, 1] && s.args.count() == 19));
        assert!(rec_usel.iter().any(|s| s.kernel == "ferrite_w97_attn_usel_fallback_pair_i8_paged" && s.block == [32, 1, 1] && s.args.count() == 17));

        // Verify interleaved prefill (`set_spec_anchor_mode(false)`) preserves sibling
        // `gdn_src_slots`, while `restore_spec_state_slots`, `flush_gdn_snap_slot`, and
        // `reset_decode_slot` update ONLY their targeted slots.
        backend.set_zero_copy_gdn_restore(true);
        backend.set_spec_anchor_mode(true);
        backend.gdn_src_slots = [2, 5, 1, 4];
        backend.set_spec_anchor_mode(false);
        assert_eq!(
            backend.gdn_src_slots(),
            [2, 5, 1, 4],
            "paged_qsa_mode must preserve sibling gdn_src_slots across interleaved prefill"
        );
        backend.set_spec_anchor_mode(true);
        backend
            .restore_spec_state_slots(&[3, 1], &[4, 8], 8)
            .expect("restore_spec_state_slots");
        assert_eq!(backend.gdn_src_slots(), [2, -1, 1, 3]);
        backend.flush_gdn_snap_slot(3).expect("flush slot 3");
        assert_eq!(backend.gdn_src_slots(), [2, -1, 1, -1]);
        backend.reset_decode_slot(2).expect("reset slot 2");
        assert_eq!(backend.gdn_src_slots(), [2, -1, -1, -1]);

        // Verify single-seq per-slot checkpoint save/restore and CoW / page backup.
        backend.exact_scratch.as_mut().unwrap().qsa_pages = 256;
        let ckpt = backend
            .save_recurrent_checkpoint_slot(0)
            .expect("save slot 0 checkpoint");
        assert_eq!(
            backend.gdn_src_slots()[0],
            -1,
            "save_recurrent_checkpoint_slot must flush pending zero-copy snap first"
        );
        assert_eq!(
            ckpt.gdn_state.len(),
            backend.exact_scratch().as_ref().unwrap().gdn_state_all.byte_len / 4
        );
        backend
            .restore_recurrent_checkpoint_slot(3, &ckpt)
            .expect("restore single-seq checkpoint into slot 3");
        backend.copy_qsa_kv_page(0, 5).expect("CoW page copy");
        let pg_bak = backend
            .save_qsa_kv_pages(&[0, 1, 5])
            .expect("save scattered physical pages");
        assert_eq!(pg_bak.n_pages, 3);
        backend
            .restore_qsa_kv_pages(&[10, 11, 12], &pg_bak)
            .expect("restore into contiguous destination pages");

        // Verify lm_head_topk_from_last_step_into supports row 31 (LM_TOPK_MAX_ROWS = 32).
        backend.last_lm_batch_t = 32;
        backend.host_topk_synced.set(true);
        unsafe {
            let logits = std::slice::from_raw_parts_mut(
                backend.host_topk_logits.as_mut_ptr().cast::<f32>(),
                LM_TOPK_MAX_ROWS * 64,
            );
            let ids = std::slice::from_raw_parts_mut(
                backend.host_topk_ids.as_mut_ptr().cast::<i32>(),
                LM_TOPK_MAX_ROWS * 64,
            );
            logits.fill(f32::NAN);
            ids.fill(-1);
            logits[31 * 64] = 9.5;
            ids[31 * 64] = 1234;
            logits[31 * 64 + 1] = 8.25;
            ids[31 * 64 + 1] = 5678;
        }
        let mut top = Vec::new();
        backend.lm_head_topk_from_last_step_into(31, 2, &mut top);
        assert_eq!(top, vec![(1234, 9.5), (5678, 8.25)]);

        // Verify prewarm_spec_verify_graphs_paged captures graphs and restores state cleanly.
        backend.set_active_slots(&[2]).expect("restore slot 2");
        backend.set_exact_hip_graph(true);
        backend.set_aql_tape_enabled(false);
        let captured = backend
            .prewarm_spec_verify_graphs_paged(&[1, 2, 4], &[4, 8], &[0])
            .expect("prewarm_spec_verify_graphs_paged");
        assert_eq!(captured, 6, "3 batch sizes x 2 widths x 1 bucket = 6 graphs");
        assert_eq!(backend.active_slots(), &[2]);
        assert_eq!(backend.host_page_tables[2][0], 10);
        assert_eq!(backend.host_page_tables[0][0], u32::MAX);
    }

    /// Tier 3A completion — the exact i4r store twins share the i8 launch
    /// contract, the multiseq companion map is dtype-aware, and the real
    /// exact packer emits the i4r page/scale strides (128 B code rows, two
    /// f32 scales per slot) while the i8 pack stays bit-identical.
    #[test]
    fn exact_i4r_store_dispatch_and_pack_contract() {
        assert_eq!(exact_kernel_block_threads("ferrite_qknorm_rope_kv_store_exact_i4r"), 256);
        assert_eq!(
            exact_kernel_block_threads("ferrite_qknorm_rope_kv_store_exact_i4r_multiseq"),
            256
        );
        assert_eq!(
            exact_multiseq_kernel(
                PlanPhase::ExactQsaQkNormRopeKv,
                "ferrite_qknorm_rope_kv_store_exact_i4r"
            ),
            Some("ferrite_qknorm_rope_kv_store_exact_i4r_multiseq")
        );
        assert_eq!(
            exact_multiseq_kernel(PlanPhase::ExactQsaAttn, "ferrite_attn_qsa_exact_i4r"),
            Some("ferrite_attn_qsa_exact_i4r_multiseq")
        );
        // The i8 default maps exactly as before the dtype switch.
        assert_eq!(
            exact_multiseq_kernel(
                PlanPhase::ExactQsaQkNormRopeKv,
                "ferrite_qknorm_rope_kv_store_exact_i8"
            ),
            Some("ferrite_qknorm_rope_kv_store_exact_i8_multiseq")
        );
        assert_eq!(
            exact_multiseq_kernel(PlanPhase::ExactQsaAttn, "ferrite_attn_qsa_exact_i8"),
            Some("ferrite_attn_qsa_exact_i8_multiseq")
        );

        let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
        let c = 4usize;
        let (_scratch, bindings) = wave16_scratch_bindings(c);
        let mut planner = ferrite_hal::arena::VramArenaPlanner::new(1 << 31);
        let exact = ExactScratchLayout::carve_exact_batched(&mut planner, &cfg, c, c, EXACT_QSA_MAX_PAGES)
            .expect("batched exact carve");
        let off = exact_offsets(&cfg, 32);
        let ctx = ExactStepCtx {
            control_dev: 0x1000,
            arena_base: 0,
            batch_t: c,
            cfg: &cfg,
            gdn_n_v_heads: 32,
            n_seqs: c,
            seq: 0,
            state_seq: 0,
            spec: None,
            spec_block: 0,
            pk_moe: false,
        };
        let pack = |kernel: &'static str| -> Vec<u64> {
            let step = KernelStep {
                ordinal: 0,
                kernel,
                phase: PlanPhase::ExactQsaQkNormRopeKv,
                layer: Some(3),
            };
            let mut args = KernelArgs::new();
            pack_exact_args(&mut args, &step, &ctx, &exact, &bindings, &off, 0);
            let n = args.count();
            let raw = args.as_param_ptrs();
            (0..n).map(|i| unsafe { raw[i].cast::<u64>().read_unaligned() }).collect()
        };
        let i8 = pack("ferrite_qknorm_rope_kv_store_exact_i8_multiseq");
        let i4r = pack("ferrite_qknorm_rope_kv_store_exact_i4r_multiseq");
        assert_eq!(i8.len(), 27, "27 args per the multiseq .hip signature");
        assert_eq!(i4r.len(), 27);
        let pages = exact.qsa_pages.max(1) as u64;
        let nkv = cfg.n_kv_heads as u64;
        let slots = EXACT_QSA_PAGE_SLOTS as u64;
        let hd = cfg.head_dim as u64;
        assert_eq!(i8[23], pages * nkv * slots * hd, "i8 pool_row (bytes)");
        assert_eq!(i8[24], pages * nkv * slots, "i8 scale_row (f32)");
        assert_eq!(i4r[23], pages * nkv * slots * (hd / 2), "i4r pool_row (bytes)");
        assert_eq!(i4r[24], pages * nkv * slots * 2, "i4r scale_row (f32)");
        // The layer pool base follows the dtype stride (arg 9 = k_pages);
        // layer 3 -> qsa_idx 0 keeps the plane base itself.
        assert_eq!(
            i4r[9],
            exact.qsa_k_pages_all.byte_offset as u64,
            "qsa_idx 0 layer base = plane base (arena_base = 0)"
        );
    }

    #[test]
    fn paged_qsa_fails_closed_on_i4r_kv_dtype() {
        assert!(validate_paged_kv_dtype(ferrite_kv::KvDtype::I8).is_ok());
        let err = validate_paged_kv_dtype(ferrite_kv::KvDtype::I4R).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("i4r") && msg.contains("i8"), "unexpected err: {msg}");
    }

    #[test]
    fn cacheable_width_gate_lru_eviction_and_seen_cap() {
        // 1. Standard width gate: powers of 2 (1..=2048) or spec_anchor_mode=true.
        for pow2 in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let k: ExactGraphKey = (pow2, 1, 0, false, false, 0, true, false, true, false);
            assert!(is_cacheable_trunk_width(&k), "pow2={pow2} must be cacheable");
        }
        for rem in [3usize, 6, 37, 347, 871, 4096] {
            let non_spec: ExactGraphKey = (rem, 1, 0, false, false, 0, true, false, true, false);
            assert!(
                !is_cacheable_trunk_width(&non_spec),
                "remainder={rem} with spec_anchor_mode=false must skip capture"
            );
            let spec_anchor: ExactGraphKey = (rem, 1, 0, true, true, 0, true, false, true, false);
            assert!(
                is_cacheable_trunk_width(&spec_anchor),
                "spec_anchor_mode=true must remain cacheable for width={rem}"
            );
        }

        // 2. Shared LRU helper contract (used by AqlTrunkState::tapes, exact_graphs, exact_split_graphs).
        let mut map: HashMap<ExactGraphKey, u32> = HashMap::new();
        let mut lru: HashMap<ExactGraphKey, u64> = HashMap::new();
        let mut tick = 0u64;
        let mut evict_syncs = 0usize;
        let mk = |t: usize| -> ExactGraphKey { (t, 1, 0, false, false, 0, true, false, true, false) };
        insert_lru_cached(&mut map, &mut lru, &mut tick, 2, mk(1), 10, || {
            evict_syncs += 1;
            Ok(())
        })
        .unwrap();
        insert_lru_cached(&mut map, &mut lru, &mut tick, 2, mk(2), 20, || {
            evict_syncs += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(evict_syncs, 0);
        // Touch mk(1) so mk(2) becomes the LRU victim.
        touch_lru_map(&mut lru, &mut tick, &mk(1));
        insert_lru_cached(&mut map, &mut lru, &mut tick, 2, mk(4), 40, || {
            evict_syncs += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(evict_syncs, 1);
        assert_eq!(map.len(), 2);
        assert_eq!(lru.len(), 2);
        assert!(map.contains_key(&mk(1)));
        assert!(!map.contains_key(&mk(2)), "LRU entry mk(2) must be evicted");
        assert!(map.contains_key(&mk(4)));

        // 3. Backend exact_graphs LRU eviction, exact_graph_seen cap, and remainder skip.
        let _guard = FAKE_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_live();
        let kernels = LoadedKernelTable::load_from_paths(
            &rt,
            &fake_module_specs()
                .iter()
                .map(|(p, k)| (*p, k.as_slice()))
                .collect::<Vec<_>>(),
        )
        .expect("fake kernel table must load");
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let upload = synthetic_w5_plan();
        let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            kernels,
            2usize << 30,
            &cfg,
            1024,
            1,
            &upload,
            None,
        )
        .expect("fake exact backend must build");
        assert_eq!(backend.max_exact_graphs, DEFAULT_MAX_EXACT_GRAPHS);
        assert_eq!(backend.max_exact_split_graphs, DEFAULT_MAX_EXACT_SPLIT_GRAPHS);
        backend.set_wide_hip_graph(true);
        backend.set_spec_anchor_mode(false);
        backend.max_exact_graphs = 2;

        let emb_row: Vec<u16> = vec![0x3C00u16; cfg.hidden_size];

        // Random prefill remainder lengths (37, 347, 871) execute directly without populating
        // exact_graphs, exact_graph_seen, or AqlTrunkState::tapes.
        for rem in [37usize, 347, 871] {
            let refs = vec![emb_row.as_slice(); rem];
            let ids = vec![7i64; rem];
            let pos: Vec<u32> = (0..rem as u32).collect();
            for _ in 0..3 {
                fake_reset(&rt);
                backend
                    .execute_exact_trunk_step_positions(
                        StepControlSlot::default(),
                        &refs,
                        &ids,
                        &pos,
                        None,
                    )
                    .unwrap();
                assert_eq!(fake_get(&rt, "begin_capture"), 0);
                assert_eq!(fake_get(&rt, "graph_launch"), 0);
                assert!(fake_get(&rt, "launch") > 0);
            }
            let rem_key: ExactGraphKey = (rem, 1, 0, false, false, 0, true, false, true, false);
            assert!(
                !backend
                    .ensure_aql_tape_compiled(rem_key, rem, true, true, false)
                    .unwrap(),
                "non-standard width {rem} must not compile AQL PassTape"
            );
        }
        assert_eq!(backend.exact_graph_count(), 0);
        assert!(backend.exact_graph_seen.is_empty());

        // Capture t=1 and t=2 (cap=2), touch t=1 via replay, then capture t=4 -> evicts t=2.
        let run_pow2 = |backend: &mut Gfx1201LiveBackend, t: usize| {
            let refs = vec![emb_row.as_slice(); t];
            let ids = vec![7i64; t];
            let pos: Vec<u32> = (0..t as u32).collect();
            backend
                .execute_exact_trunk_step_positions(
                    StepControlSlot::default(),
                    &refs,
                    &ids,
                    &pos,
                    None,
                )
                .unwrap();
        };
        for _ in 0..2 {
            run_pow2(&mut backend, 1);
            run_pow2(&mut backend, 2);
        }
        assert_eq!(backend.exact_graph_count(), 2);
        // Replay t=1 to bump its LRU tick above t=2.
        fake_reset(&rt);
        run_pow2(&mut backend, 1);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);
        assert_eq!(fake_get(&rt, "begin_capture"), 0);

        // Capture t=4 (2 calls): must evict t=2 and keep t=1 + t=4.
        for _ in 0..2 {
            run_pow2(&mut backend, 4);
        }
        assert_eq!(backend.exact_graph_count(), 2);
        assert!(backend.exact_graphs.contains_key(&mk(1)));
        assert!(!backend.exact_graphs.contains_key(&mk(2)));
        assert!(backend.exact_graphs.contains_key(&mk(4)));
        assert_eq!(backend.exact_graph_lru.len(), 2);

        // Replaying t=1 still hits without recapture; calling t=2 must recapture & evict t=4.
        fake_reset(&rt);
        run_pow2(&mut backend, 1);
        assert_eq!(fake_get(&rt, "begin_capture"), 0);
        assert_eq!(fake_get(&rt, "graph_launch"), 1);

        fake_reset(&rt);
        run_pow2(&mut backend, 2);
        assert_eq!(fake_get(&rt, "begin_capture"), 1);
        assert_eq!(backend.exact_graph_count(), 2);
        assert!(backend.exact_graphs.contains_key(&mk(1)));
        assert!(backend.exact_graphs.contains_key(&mk(2)));
        assert!(!backend.exact_graphs.contains_key(&mk(4)));

        // exact_graph_seen stays strictly <= MAX_EXACT_GRAPH_SEEN while retaining cached keys.
        for bucket in 1..=2500u32 {
            let k: ExactGraphKey = (1, 1, 0, false, false, bucket, true, false, true, false);
            backend.bump_exact_graph_seen(k);
            assert!(backend.exact_graph_seen.len() <= MAX_EXACT_GRAPH_SEEN);
        }
        assert!(backend.exact_graph_seen.contains_key(&mk(1)));
        assert!(backend.exact_graph_seen.contains_key(&mk(2)));
    }
}
