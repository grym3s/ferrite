//! Wave 5 Slice B — resolved VRAM weight bindings + activation scratch layout.
//!
//! Two startup-time pieces the live `gfx1201` backend needs before the
//! arena freeze:
//!
//! - [`ModelWeightBindings::from_upload_plan`] walks a [`WeightUploadPlan`]
//!   and resolves exact VRAM device addresses (`u64`) for every weight the
//!   decode tape touches: the 40 trunk layers' per-layer planes, the token
//!   embedding, the LM head, and the 5 DFlash2 drafter layers. Wave 10
//!   Slice B extends the per-layer resolution to the COMPLETE trunk tensor
//!   set (see the Wave 10 table below) and [`ModelWeightBindings::
//!   verify_all_trunk_weights_bound`] proves the full 40-layer binding. It
//!   reports `resolved_experts` (10,240 distinct routed experts on the real
//!   `.rad`) and `resolved_layers`, and re-verifies the plan's 256 B
//!   alignment and zero-overlap invariants before answering.
//! - [`ActivationScratchLayout::carve`] carves every transient activation
//!   plane (HC stream, int8 norm planes, GDN ping-pong state, router ids,
//!   MoE mid planes, DFlash2 taps, logits partials) from a [`VramArena`]
//!   (or a standalone [`VramArenaPlanner`] — both implement
//!   [`ScratchCarver`]) before the arena freeze, so steady state does
//!   `0` `hipMalloc` (AGENTS.md §2.3).
//!
//! Weight-name mapping (pinned Qwen4-35B-A3B `.rad` shapes, verified
//! 2026-12-15 against the live container):
//!
//! | field                | `.rad` entry                              | shape            |
//! |----------------------|-------------------------------------------|------------------|
//! | `hc_alpha`           | `blk.N.attn_hc_inject.weight`             | `[4, hc*hidden]` |
//! | `norm_w`             | `blk.N.attn_hc_norm.weight`               | `[hc*hidden]`    |
//! | `attn_or_gdn_w`      | QSA: `blk.N.attn_qg.weight`; GDN: `blk.N.ssm_inz.weight` | see `model.rs` layer schedule |
//! | `router_w`           | `blk.N.ffn_gate_inp.weight`               | `[256, hidden]`  |
//! | `moe_gate_up_base`   | `blk.N.ffn_gate_up_exps.0.weight`         | `[2*inter, hidden]` |
//! | `moe_down_base`      | `blk.N.ffn_down_exps.0.weight`            | `[hidden, inter]`|
//! | `shared_exp_w`       | `blk.N.ffn_gate_up_shexp.weight`          | `[2*inter, hidden]` |
//! | `ple_proj_w`         | `blk.1.ple_value.weight` (layer 1 only)   | `[hidden, hidden]` |
//! | `embed_tokens`       | `token_embd.weight`                       | `[vocab, hidden]` |
//! | `lm_head`            | `output.weight`                           | `[vocab, hidden]` |
//! | DFlash2 layer `N`    | `dflash.blk.N.*`                          | drafter block    |
//!
//! Wave 10 Slice B — the COMPLETE trunk tensor set, verified directly on
//! the live `qwen4-35b-a3b` `.rad` container:
//!
//! | field                              | `.rad` entry (all 40 layers)                     |
//! |------------------------------------|--------------------------------------------------|
//! | `hc.attn_hc_{down,inject,norm,up}` | `blk.N.attn_hc_{down,inject,norm,up}.weight`     |
//! | `hc.ffn_hc_{down,inject,norm,up}`  | `blk.N.ffn_hc_{down,inject,norm,up}.weight`      |
//! | `ffn_down_shexp` / `ffn_gate_shexp`| `blk.N.ffn_{down,gate}_shexp.weight`             |
//! | `gdn` (30 layers, `N % 4 != 3`)    | `blk.N.ssm_{inz.weight, ab.weight, conv1d.weight, a_log, dt.bias, norm.weight, out.weight}` |
//! | `qsa` (10 layers, `N % 4 == 3`)    | `blk.N.{attn_qg, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm, qsa_qk, qsa_q_norm, qsa_k_norm}.weight` |
//! | `routed_{gate_up,down}_experts`    | `blk.N.ffn_{gate_up,down}_exps.E.weight` (256 per layer) |
//! | `output_hc_{norm,up,down}`         | `output_hc_{norm,up,down}.weight`                |
//!
//! The live `.rad` records every `blk.N.attn_hc_*` / `blk.N.ffn_hc_*`
//! entry (and the `blk.1.ple_*` entries) with `placement.layer == -1`, so
//! `from_upload_plan` parses the layer back out of the `blk.<N>.` name
//! prefix whenever the placement layer is negative (see
//! [`resolve_layered`]).
//!
//! Wave 17 Slice B — encoding-aware device layout:
//! [`ModelWeightBindings::from_upload_plan_with_rad`] walks the plan's
//! `VramResident` placements through
//! [`ferrite_weights::compute_plane_offsets`] and lays the REPACKED device
//! streams out in plan order (256 B aligned, zero overlap), because a
//! repacked tensor's `device_bytes` can exceed its file `bytes` (the live
//! w4nl down experts grow 532,480 B -> 540,672 B when the per-row f32
//! scale plane becomes per-64-K E4M3). Every address then points into that
//! device layout, and every entry with a companion scale table records
//! `codes_addr -> codes_addr + scales_offset` in [`ModelWeightBindings::scale_addrs`],
//! so kernels taking `(codes_ptr, scales_ptr)` bind the EXACT VRAM scale
//! address instead of reusing the codes base.
//! [`Gfx1201LiveBackend::upload_weights`](crate::gfx1201_backend::Gfx1201LiveBackend::upload_weights)
//! DMAs the same layout via `ferrite_weights::stream_prepared_chunks`.
//!
//! Invariants (AGENTS.md §2.4): arena alignment rounds UP
//! (`align_up(n, a) = n.div_ceil(a) * a`, never bare `div_ceil`), every
//! resolved offset is 256 B aligned, and placements never overlap.
//! Zero HTTP/JSON deps (ADR 0001).

use std::collections::HashMap;
use std::fmt;

use ferrite_hal::arena::{VramArenaPlanner, VramSlice};
use ferrite_hal::hsa_aql::VramArena;
use ferrite_hal::HalError;
use ferrite_weights::{
    compute_plane_offsets, DevicePlaneLayout, EncodingKind, MappingTier, RadContainer, VRAM_ALIGN,
    WeightPlacement, WeightUploadPlan,
};

use crate::model::Qwen4ModelConfig;
use crate::ple_exact::{PLE_EMBED_DIM, PLE_HIST, PLE_HN, PLE_N_EMBD};

/// Pinned routed-expert intermediate dim: the live `.rad` carries
/// `blk.N.ffn_gate_up_exps.E.weight` as `[1024, 2048]` (gate+up fused,
/// `2 * 512` rows) and `blk.N.ffn_down_exps.E.weight` as `[2048, 512]`.
/// The activation scratch sizes follow the container, not a CLI knob.
const MOE_INTER_DIM: usize = 512;
/// Pinned Qwen4-35B-A3B hidden size (the routed families' k_dim).
const MOE_HIDDEN_DIM: usize = 2048;

/// Wave 24B — TrellisU4 device-stream stride fallbacks for plans that
/// carry fewer than two experts per family (the synthetic unit-test
/// plans): the repacked stream is `[codes][f32 per-row scales]`, so the
/// gate_up stride is `2*inter*(hidden/2) + 2*inter*4` = 1,052,672 B and
/// the down stride is `hidden*(inter/2) + hidden*4` = 532,480 B. The
/// live route measures the real placement stride instead (see
/// `ModelWeightBindings::moe_gate_up_stride_bytes`).
const TRELLIS_U4_GU_STRIDE_FALLBACK: u64 =
    (2 * MOE_INTER_DIM) as u64 * (MOE_HIDDEN_DIM as u64 / 2) + (2 * MOE_INTER_DIM) as u64 * 4;
const TRELLIS_U4_DN_STRIDE_FALLBACK: u64 =
    MOE_HIDDEN_DIM as u64 * (MOE_INTER_DIM as u64 / 2) + MOE_HIDDEN_DIM as u64 * 4;

/// Wave 14 Slice C: M=16 grouped-MoE tile height / router top-k (twins of
/// `scheduler::MOE_TILE_M` / `scheduler::MOE_TOP_K`). The zero-alloc
/// grouped descriptor slices are sized for the worst case
/// `max_groups = max_t * MOE_TOP_K` (every routed slot its own group).
const MOE_TILE_M: usize = 16;
const MOE_TOP_K: usize = 8;

/// GDN short-conv channel count for the pinned geometry: the depthwise
/// conv1d (width 4) runs over the mixed q/k/v input of the K=V=128 head
/// schedule, `(2 * n_k_heads + n_v_heads) * 128 = 6144` channels
/// (`ferrite_gdn_conv_scan.hip`).
pub const GDN_CONV_CHANNELS: usize = 6144;

/// Wave 20: minimum V heads the `gdn_state_ping` / `gdn_state_pong`
/// planes are carved for. The live `.rad` carries
/// `text_config.linear_num_value_heads = 32`, but a config built from
/// the pinned fallback (`qwen4_35b_a3b()`, `n_v_heads = 16`) used to
/// carve 1 MiB planes while `ferrite_gdn_recurrent_k128_v128` launched 32 V
/// heads and wrote 2 MiB — a +1 MiB overflow that smashed the router,
/// MoE and `grp_*` descriptor planes. The carve floor makes the overflow
/// structurally impossible even when the container keys are absent.
pub const GDN_STATE_MIN_HEADS: usize = 32;

/// GDN conv rollback ring rows: `3` committed history rows + the DFlash2
/// flat-chain draft bound `max_spec = 7` (`ring = 3 + max_spec`,
/// `ferrite_gdn_conv_scan.hip` header).
pub const GDN_CONV_MAX_SPEC: usize = 7;
pub const GDN_CONV_RING_ROWS: usize = 3 + GDN_CONV_MAX_SPEC;

/// QSA fused QK-norm/RoPE head tasks per token: `n_q_heads 16 + n_kv_heads
/// 2` (`ferrite_qknorm_rope_kv.hip` grid y extent).
pub const QSA_NORM_TASKS: usize = 18;
pub const QSA_NORM_Q_HEADS: usize = 16;
pub const QSA_NORM_KV_HEADS: usize = 2;

/// QSA RoPE cos/sin table rows: precomputed f32 `[n_positions, 32]`
/// planes. 4096 rows (512 KiB each) is the startup placeholder capacity;
/// Wave 78A: positions at or above this bound no longer read the table —
/// the exact QK-norm/RoPE kernels compute `cosf/sinf(pos * rope_freq)`
/// on the fly, so the context limit is the page pool, not the table.
pub const QSA_ROPE_ROWS: usize = 4096;

/// Returns `true` when `FERRITE_ENABLE_LORA=1` is set so
/// [`ActivationScratchLayout::carve`] reserves the Tier 2 `lora_side_branch`
/// working set (`+35.09 MiB` at `T=2048` with fold-in-place). When unset (the
/// idle default), `lora_side_branch` is carved as `0` bytes.
pub fn lora_enabled_from_env() -> bool {
    std::env::var("FERRITE_ENABLE_LORA")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Ferrite v0.3 Tier 2 — the LoRA side-branch working-set geometry pins.
/// The `lora_side_branch` scratch plane carries one 16-word descriptor slot
/// per module (`rank == 0` -> inert) plus the one-module-sized `A_rot` / `B`
/// / `x_rot` working set (fold-in-place into the projection output plane).
/// Sized for rank up to 64, widest mapped input 4096 (`out_proj`/`o_proj`),
/// and widest mapped output 8192 (`attn_qg`/`in_proj_qkv`).
pub const LORA_MAX_STEPS: usize = 1024;
pub const LORA_MAX_RANK: usize = 64;
pub const LORA_MAX_IN: usize = 4096;
pub const LORA_MAX_OUT: usize = 8192;
/// Descriptor slot size in bytes (16 x u32). Offsets `[0..=2]` are BYTE
/// offsets from `side_base`; `[3]`/`[10]` carry the absolute 64-bit fold
/// target address; `[11]` is `fold_col_off`; `[12]`/`[13]` carry FP8 scales.
pub const LORA_DESC_SLOT_BYTES: usize = 64;
/// Descriptor words consumed by the FP8 / Micro-TTT side-branch kernels (0..=13).
pub const LORA_DESC_WORDS: usize = 14;
/// Bytes of the descriptor region (one slot per module).
pub const LORA_DESC_BYTES: usize = LORA_MAX_STEPS * LORA_DESC_SLOT_BYTES;
/// Bytes of the A_rot region ([LORA_MAX_RANK, LORA_MAX_IN] f32; FP8 uses 1/4).
pub const LORA_A_BYTES: usize = LORA_MAX_RANK * LORA_MAX_IN * 4;
/// Bytes of the B region ([LORA_MAX_OUT, LORA_MAX_RANK] f32; FP8 uses 1/4).
pub const LORA_B_BYTES: usize = LORA_MAX_OUT * LORA_MAX_RANK * 4;

/// Wave 24B — exact-trunk geometry pins (the live Qwen4-35B-A3B
/// container; cited from `ferrite_gdn_qsa_parity.rs` and `ferrite_parity.rs`
/// T22-T27). The exact trunk's per-layer GDN state, conv history and
/// QSA page pools are carved per layer kind instead of ping-pong/
/// single-layer, and `selected_pages` carries the attention kernel's
/// 512-slot selection window.
/// QSA KV page slots per page (the paged-KV block size).
pub const EXACT_QSA_PAGE_SLOTS: usize = 4;
/// Startup QSA page-pool capacity per QSA layer (the 256-page
/// placeholder; the live paged-KV manager owns growth).
pub const EXACT_QSA_MAX_PAGES: usize = 256;
/// Wave 78A — the live container's `max-model-len`: 655,360 tokens =
/// 163,840 pages of 4 slots. `FERRITE_MAX_CONTEXT` (tokens) resolves the
/// carved page pool up to this budget; the default keeps the 256-page
/// placeholder so unit-test / one-shot benchmark arenas stay tiny.
pub const EXACT_QSA_MAX_CONTEXT: usize = 655_360;
/// Wave 78A — the default `FERRITE_MAX_CONTEXT` in tokens (256 pages x 4).
pub const EXACT_QSA_DEFAULT_MAX_CONTEXT: usize = EXACT_QSA_MAX_PAGES * EXACT_QSA_PAGE_SLOTS;

/// Wave 78A: QSA page-pool capacity for one max-context budget (tokens).
pub const fn qsa_pages_for_max_context(max_context: usize) -> usize {
    max_context.div_ceil(EXACT_QSA_PAGE_SLOTS)
}

/// Wave 78A: resolve the QSA page-pool capacity from `FERRITE_MAX_CONTEXT`
/// (tokens). Unset or unparsable falls back to the historical 256-page
/// placeholder. EVERY consumer — the exact carve, the packer page/scale
/// strides, the bounds audit and the ferrited capacity probe — must read this
/// one resolver so the geometry can never disagree.
pub fn qsa_pages_from_env() -> usize {
    let ctx = std::env::var("FERRITE_MAX_CONTEXT")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v >= EXACT_QSA_PAGE_SLOTS)
        .unwrap_or(EXACT_QSA_DEFAULT_MAX_CONTEXT);
    qsa_pages_for_max_context(ctx)
}

/// Wave 78A — one NeoX RoPE inverse frequency `theta^(-2i/64)` (n_rot = 64
/// -> 32 frequencies per row). The host table builders and the parity test
/// share it verbatim, so `pos < QSA_ROPE_ROWS` stays bit-identical to the
/// historical inline formula.
pub fn rope_freq(i: usize, theta: f32) -> f32 {
    1.0f32 / theta.powf((2 * i) as f32 / 64.0)
}

/// Wave 78A — table cos at (pos, freq index i); the on-the-fly device
/// branch mirrors this formula with `cosf`.
pub fn rope_cos_at(pos: u32, theta: f32, i: usize) -> f32 {
    (pos as f32 * rope_freq(i, theta)).cos()
}

/// Wave 78A — table sin at (pos, freq index i); the on-the-fly device
/// branch mirrors this formula with `sinf`.
pub fn rope_sin_at(pos: u32, theta: f32, i: usize) -> f32 {
    (pos as f32 * rope_freq(i, theta)).sin()
}

/// Wave 78A — the pure per-position page mapping the backend's QSA staging
/// uses: `slot_to_page = pos / 4` and the contiguous prefix selection
/// window `min(ceil((pos + 1) / 4), sel_stride)`. The selection ids are the
/// page prefix `0..n_sel`, so `n_sel <= sel_stride` is the OOB bound the
/// attention kernels rely on (`selected_pages` row stride).
pub const fn qsa_page_mapping(pos: u32, sel_stride: usize) -> (u32, u32) {
    let page = pos / EXACT_QSA_PAGE_SLOTS as u32;
    let raw_sel = ((pos as usize).wrapping_add(1)).div_ceil(EXACT_QSA_PAGE_SLOTS);
    let n_sel = (if raw_sel < sel_stride { raw_sel } else { sel_stride }) as u32;
    (page, n_sel)
}
/// `selected_pages` stride per token in the exact attention kernel.
pub const EXACT_QSA_SELECTED_STRIDE: usize = 512;
/// Wave 79A — number of leading attention-sink pages (`16 x 4 = 64`
/// tokens) retained whenever `total_pages > sel_stride`.
pub const QSA_SINK_PAGES: usize = 16;

/// Wave 79A — fill one token's `selected_pages` row for query position
/// `pos` within `sel_stride` (`EXACT_QSA_SELECTED_STRIDE = 512`) and
/// return `n_sel`:
/// - Short context (`total_pages <= cap`): fills `0..total_pages`,
///   100% bit-identical to the historical contiguous prefix selection.
/// - Long context (`total_pages > cap`): keeps `QSA_SINK_PAGES` (16)
///   leading sink pages (`0..16`) plus the `cap - sink` (496)
///   most-recent pages `(total_pages - recent)..total_pages` (including
///   the query's own page `pos / 4`).
///
/// The exact attention kernels (`ferrite_attn_qsa_exact_i8` and
/// `ferrite_attn_qsa_exact_i8_multiseq`) causally mask each slot using its
/// absolute token position `cur_page * 4 + s <= pos_q`, so non-contiguous
/// page IDs (`0..16` + recent) are masked identically.
pub fn qsa_fill_selected_pages(pos: u32, sel_stride: usize, out: &mut [i32]) -> u32 {
    let cap = sel_stride.min(out.len());
    let total_pages = (pos as usize + 1).div_ceil(EXACT_QSA_PAGE_SLOTS);
    if total_pages <= cap {
        for (i, slot) in out[..total_pages].iter_mut().enumerate() {
            *slot = i as i32;
        }
        return total_pages as u32;
    }
    let sink = QSA_SINK_PAGES.min(cap);
    let recent = cap - sink;
    let recent_start = total_pages - recent;
    for (i, slot) in out[..sink].iter_mut().enumerate() {
        *slot = i as i32;
    }
    for (i, slot) in out[sink..cap].iter_mut().enumerate() {
        *slot = (recent_start + i) as i32;
    }
    cap as u32
}
/// GDN head dimension (K = V = 128; `linear_key_head_dim`).
pub const EXACT_GDN_HEAD_DIM: usize = 128;
/// HC low-rank dim (`blk.N.attn_hc_down.weight` rows = 256 = hc * 64;
/// the `.rad` metadata carries `hc_lowrank = 256`). The exact HC read's
/// z plane and the `down_inj`/`up_mix` kernels' `lr` argument.
pub const EXACT_HC_LOW_RANK: usize = 256;

/// Why a binding resolution failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindingsError {
    /// A required weight entry name has no placement in the upload plan.
    MissingPlacement(String),
    /// The entry exists but carries no VRAM offset (not `VramResident`).
    NoVramOffset(String),
    /// The plan broke an alignment / overlap / count invariant.
    Invariant(String),
    /// Wave 17: the device-plane layout of one placement failed to compute
    /// (unknown encoding, missing plane, or a shape contract break).
    PlaneLayout(String),
}

impl fmt::Display for BindingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPlacement(name) => write!(f, "missing VramResident placement: {name}"),
            Self::NoVramOffset(name) => write!(f, "placement has no VRAM offset: {name}"),
            Self::Invariant(msg) => write!(f, "binding invariant: {msg}"),
            Self::PlaneLayout(msg) => write!(f, "device plane layout: {msg}"),
        }
    }
}

impl std::error::Error for BindingsError {}

/// Wave 17 Slice B — the device-plane placement of one `VramResident`
/// entry: where the repacked device stream sits in the weight region and
/// its exact codes / scales / total byte geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePlacementInfo {
    /// Index into the container's weight directory.
    pub entry_idx: usize,
    /// 256 B-aligned byte offset of the repacked device stream inside the
    /// weight region. The plan's file-byte `vram_offset` is deliberately
    /// NOT reused: repacked streams can be larger than the file span.
    pub device_offset: u64,
    /// Exact codes / scales / total byte layout of the repacked stream.
    pub layout: DevicePlaneLayout,
}

/// Lay every `VramResident` placement in plan (movement-unit) order by
/// its REPACKED [`DevicePlaneLayout.device_bytes`], 256 B aligned, so two
/// device streams never overlap even when `device_bytes != placement.bytes`
/// (the live w4nl down experts: 598,288 B file span -> 540,672 B device
/// span). Returns the per-entry layout plus the total aligned span.
///
/// This is the single offset contract shared by
/// [`ModelWeightBindings::from_upload_plan_with_rad`] (bindings) and
/// [`Gfx1201LiveBackend::upload_weights`](crate::gfx1201_backend::Gfx1201LiveBackend::upload_weights)
/// (the H2D stream): both walk `plan.placements` in the same order and
/// advance the cursor by `align_up(device_bytes, VRAM_ALIGN)`.
pub fn compute_device_layout(
    rad: &RadContainer,
    plan: &WeightUploadPlan,
) -> Result<(Vec<DevicePlacementInfo>, u64), BindingsError> {
    let mut entries = Vec::new();
    let mut cursor: u64 = 0;
    for p in plan.placements.iter().filter(|p| p.tier == MappingTier::VramResident) {
        let layout = compute_plane_offsets(rad, p)
            .map_err(|e| BindingsError::PlaneLayout(format!("{}: {e}", p.name)))?;
        if layout.device_bytes == 0 {
            return Err(BindingsError::PlaneLayout(format!(
                "{}: zero device bytes",
                p.name
            )));
        }
        entries.push(DevicePlacementInfo {
            entry_idx: p.entry_idx,
            device_offset: cursor,
            layout,
        });
        cursor = (cursor + layout.device_bytes).div_ceil(VRAM_ALIGN) * VRAM_ALIGN;
    }
    Ok((entries, cursor))
}

/// Per-layer Hyper-Connection weight addrs: the 8 HC planes of one trunk
/// layer. The live `.rad` records every `blk.N.attn_hc_*` /
/// `blk.N.ffn_hc_*` entry with `placement.layer == -1`; the layer of
/// record is the `blk.<N>.` name prefix (see `from_upload_plan`).
/// `attn_hc_inject` / `attn_hc_norm` duplicate the pre-Wave-10
/// [`LayerWeightAddrs::hc_alpha`] / [`LayerWeightAddrs::norm_w`] fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HcAddrs {
    /// `blk.N.attn_hc_down.weight`.
    pub attn_hc_down: u64,
    /// `blk.N.attn_hc_inject.weight` (same address as `hc_alpha`).
    pub attn_hc_inject: u64,
    /// `blk.N.attn_hc_norm.weight` (same address as `norm_w`).
    pub attn_hc_norm: u64,
    /// `blk.N.attn_hc_up.weight`.
    pub attn_hc_up: u64,
    /// `blk.N.ffn_hc_down.weight`.
    pub ffn_hc_down: u64,
    /// `blk.N.ffn_hc_inject.weight`.
    pub ffn_hc_inject: u64,
    /// `blk.N.ffn_hc_norm.weight`.
    pub ffn_hc_norm: u64,
    /// `blk.N.ffn_hc_up.weight`.
    pub ffn_hc_up: u64,
}

/// Per-layer Gated DeltaNet weight addrs — present on the 30 GDN layers
/// (`layer % 4 != 3`), `None` on the QSA schedule. `ssm_inz` duplicates
/// [`LayerWeightAddrs::attn_or_gdn_w`] on GDN layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnAddrs {
    /// `blk.N.ssm_inz.weight`.
    pub ssm_inz: u64,
    /// `blk.N.ssm_ab.weight`.
    pub ssm_ab: u64,
    /// `blk.N.ssm_conv1d.weight`.
    pub ssm_conv1d: u64,
    /// `blk.N.ssm_a_log` (no `.weight` suffix in the `.rad` directory).
    pub ssm_a_log: u64,
    /// `blk.N.ssm_dt.bias`.
    pub ssm_dt_bias: u64,
    /// `blk.N.ssm_norm.weight`.
    pub ssm_norm: u64,
    /// `blk.N.ssm_out.weight`.
    pub ssm_out: u64,
}

/// Per-layer Qwen Sparse Attention weight addrs — present on the 10 QSA
/// layers (`layer % 4 == 3`), `None` on the GDN schedule. `attn_qg`
/// duplicates [`LayerWeightAddrs::attn_or_gdn_w`] on QSA layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QsaAddrs {
    /// `blk.N.attn_qg.weight`.
    pub attn_qg: u64,
    /// `blk.N.attn_k.weight`.
    pub attn_k: u64,
    /// `blk.N.attn_v.weight`.
    pub attn_v: u64,
    /// `blk.N.attn_output.weight`.
    pub attn_output: u64,
    /// `blk.N.attn_q_norm.weight`.
    pub attn_q_norm: u64,
    /// `blk.N.attn_k_norm.weight`.
    pub attn_k_norm: u64,
    /// `blk.N.qsa_qk.weight`.
    pub qsa_qk: u64,
    /// `blk.N.qsa_q_norm.weight`.
    pub qsa_q_norm: u64,
    /// `blk.N.qsa_k_norm.weight`.
    pub qsa_k_norm: u64,
}

/// Wave 27A — the Layer-1 PLE weight planes the GPU PLE seam consumes
/// (`blk.1.ple_*`; the live container keeps every one VramResident, so the
/// repacked weight stream already carries them and `upload_weights` DMAs
/// them with the rest). The two projection scale tables ride
/// [`ModelWeightBindings::scale_addrs`] under the `scale_addr_or_fallback`
/// contract (the codes bases are the map keys). `None` on the bindings when
/// a filtered plan drops the PLE entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleWeightAddrs {
    /// `blk.1.ple_key.weight` codes base ([8192, 2048] i8, FWHT-rotated).
    pub key_w: u64,
    /// `blk.1.ple_value.weight` codes base ([2048, 2048] i8).
    pub value_w: u64,
    /// `blk.1.ple_norm_key.weight` (BF16 [8192] gate gain).
    pub norm_key: u64,
    /// `blk.1.ple_norm_query.weight` (BF16 [8192]).
    pub norm_query: u64,
    /// `blk.1.ple_norm_conv.weight` (BF16 [8192]).
    pub norm_conv: u64,
    /// `blk.1.ple_conv.weight` (BF16 [8192, 4] depthwise conv kernel).
    pub conv_w: u64,
}

/// Resolved VRAM device addresses (`vram_base + plan offset`) for one trunk
/// layer. Every field is the exact device address of the named plane; the
/// name mapping is pinned in the module header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerWeightAddrs {
    /// Trunk layer index (0-based).
    pub layer: usize,
    /// Per-branch HC read gains / injection plane (`blk.N.attn_hc_inject.weight`).
    pub hc_alpha: u64,
    /// Per-branch HC norm plane (`blk.N.attn_hc_norm.weight`).
    pub norm_w: u64,
    /// Attention-or-GDN weight base: `blk.N.attn_qg.weight` on QSA layers
    /// (`layer % 4 == 3`), `blk.N.ssm_inz.weight` on GDN layers — the same
    /// schedule [`Qwen4ModelConfig::layer_kind`] pins.
    pub attn_or_gdn_w: u64,
    /// MoE top-8 router plane (`blk.N.ffn_gate_inp.weight`, BF16).
    pub router_w: u64,
    /// Base of the layer's routed-expert gate_up block
    /// (`blk.N.ffn_gate_up_exps.0.weight`); expert `E` sits at
    /// `+ E * gate_up_bytes` in plan order.
    pub moe_gate_up_base: u64,
    /// Base of the layer's routed-expert down block
    /// (`blk.N.ffn_down_exps.0.weight`).
    pub moe_down_base: u64,
    /// Shared-expert gate_up plane (`blk.N.ffn_gate_up_shexp.weight`).
    pub shared_exp_w: u64,
    /// PLE value projection (`blk.1.ple_value.weight`). `Some` only on the
    /// PLE layer (pinned layer 1, the same layer the injection H2D targets).
    pub ple_proj_w: Option<u64>,
    /// The layer's 8 Hyper-Connection planes (Wave 10 Slice B). The live
    /// `.rad` records them with `placement.layer == -1`; the layer of
    /// record is the `blk.<N>.` name prefix.
    pub hc: HcAddrs,
    /// Shared-expert down projection (`blk.N.ffn_down_shexp.weight`).
    pub ffn_down_shexp: u64,
    /// Shared-expert gate projection (`blk.N.ffn_gate_shexp.weight`).
    pub ffn_gate_shexp: u64,
    /// Gated DeltaNet block (`blk.N.ssm_*`) — `Some` on the 30 GDN layers
    /// (`layer % 4 != 3`), `None` on the QSA schedule.
    pub gdn: Option<GdnAddrs>,
    /// Qwen Sparse Attention block (`blk.N.attn_*` + `blk.N.qsa_*`) —
    /// `Some` on the 10 QSA layers (`layer % 4 == 3`), `None` on GDN.
    pub qsa: Option<QsaAddrs>,
}

/// Resolved VRAM device addresses for one DFlash2 drafter layer
/// (`dflash.blk.N.*`, `N` in `0..dflash2_layers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashLayerAddrs {
    /// Drafter layer index (0-based).
    pub layer: usize,
    /// `dflash.blk.N.attn_q.weight`.
    pub attn_q: u64,
    /// `dflash.blk.N.attn_k.weight`.
    pub attn_k: u64,
    /// `dflash.blk.N.attn_v.weight`.
    pub attn_v: u64,
    /// `dflash.blk.N.attn_output.weight`.
    pub attn_output: u64,
    /// `dflash.blk.N.attn_norm.weight`.
    pub attn_norm: u64,
    /// `dflash.blk.N.attn_q_norm.weight`.
    pub attn_q_norm: u64,
    /// `dflash.blk.N.attn_k_norm.weight`.
    pub attn_k_norm: u64,
    /// `dflash.blk.N.ffn_gate_up.weight`.
    pub ffn_gate_up: u64,
    /// `dflash.blk.N.ffn_down.weight`.
    pub ffn_down: u64,
    /// `dflash.blk.N.ffn_norm.weight`.
    pub ffn_norm: u64,
    /// `dflash.blk.N.attn_conv_proj.weight`.
    pub attn_conv_proj: u64,
    /// `dflash.blk.N.attn_conv_base`.
    pub attn_conv_base: u64,
    /// `dflash.blk.N.ffn_conv_proj.weight`.
    pub ffn_conv_proj: u64,
    /// `dflash.blk.N.ffn_conv_base`.
    pub ffn_conv_base: u64,
}

/// All resolved weight bindings of one model: trunk layers, embedding,
/// LM head and the DFlash2 drafter block. Built once at startup from the
/// upload plan; read-only steady state.
#[derive(Clone, Debug, Default)]
pub struct ModelWeightBindings {
    /// Arena base device pointer every plan offset was added to.
    pub vram_base: u64,
    /// One entry per trunk layer, in layer order.
    pub layers: Vec<LayerWeightAddrs>,
    /// `token_embd.weight` device address.
    pub embed_tokens: u64,
    /// `output.weight` (LM head) device address.
    pub lm_head: u64,
    /// `dflash.fc.weight` device address (empty when the container has no
    /// DFlash2 block).
    pub dflash_fc: u64,
    /// `dflash.draft_head.weight` device address (0 without DFlash2).
    pub dflash_draft_head: u64,
    /// `dflash.sel_proj.weight` device address (0 without DFlash2).
    pub dflash_sel_proj: u64,
    /// One entry per DFlash2 drafter layer, in drafter order.
    pub dflash_layers: Vec<DflashLayerAddrs>,
    /// Distinct routed experts resolved (`(layer, expert)` pairs): 10,240
    /// on the real `.rad` (256 per layer x 40 layers).
    pub resolved_experts: usize,
    /// Trunk layers fully resolved.
    pub resolved_layers: usize,
    /// Routed-expert gate_up device addresses, flattened layer-major:
    /// `routed_gate_up_experts[layer * n_experts_per_layer + expert]` is
    /// the device address of `blk.<layer>.ffn_gate_up_exps.<expert>.weight`
    /// (Wave 10 Slice B).
    pub routed_gate_up_experts: Vec<u64>,
    /// Routed-expert down device addresses, same flat layout
    /// (`blk.<layer>.ffn_down_exps.<expert>.weight`).
    pub routed_down_experts: Vec<u64>,
    /// Routed experts per trunk layer (256 on the pinned container).
    pub n_experts_per_layer: usize,
    /// `output_hc_norm.weight` device address (Wave 10 Slice B).
    pub output_hc_norm: u64,
    /// `output_hc_up.weight` device address (Wave 10 Slice B).
    pub output_hc_up: u64,
    /// `output_hc_down.weight` device address — present on the live
    /// container next to `output_hc_{norm,up}` (Wave 10 Slice B).
    pub output_hc_down: u64,
    /// Wave 27A — the Layer-1 PLE weight planes ([`PleWeightAddrs`]);
    /// `None` when a filtered plan drops the `blk.1.ple_*` entries. The
    /// GPU PLE seam resolves its projection scale tables through
    /// `scale_addr_or_fallback` on the two codes bases.
    pub ple: Option<PleWeightAddrs>,
    /// Wave 17 Slice B — companion scale-table addresses: maps a bound
    /// codes device address to the EXACT VRAM address of that tensor's
    /// scale table (`codes_addr + layout.scales_offset` in the repacked
    /// device stream). Populated only by
    /// [`ModelWeightBindings::from_upload_plan_with_rad`]; empty for the
    /// plan-only route, where callers keep their legacy fallback.
    pub scale_addrs: HashMap<u64, u64>,
    /// Per-tensor `.rad` encoding kind keyed by codes device address
    /// (populated by [`ModelWeightBindings::from_upload_plan_with_rad`]; empty
    /// on the plan-only CPU test route).
    pub encoding_kinds: HashMap<u64, EncodingKind>,
    /// True when GDN input projections (`blk.*.ssm_inz.weight`) are stored as
    /// `EncodingKind::AffineI8Bf16` instead of `EncodingKind::TrellisU5`.
    pub gdn_in_proj_affine_i8: bool,
    /// True when QSA query/gate projections (`blk.*.attn_qg.weight`) are stored
    /// as `EncodingKind::AffineI8Bf16` instead of `EncodingKind::TrellisU5`.
    pub qsa_qg_proj_affine_i8: bool,
    /// Bitmask of layers (`bit l` set) whose routed `ffn_gate_up_exps` use
    /// `EncodingKind::AffineI8Bf16` instead of `EncodingKind::TrellisU4`.
    pub moe_gate_up_i8_mask: u64,
    /// Bitmask of layers (`bit l` set) whose routed `ffn_down_exps` use
    /// `EncodingKind::AffineI8Bf16` instead of `EncodingKind::TrellisU4`.
    pub moe_down_i8_mask: u64,
    /// Wave 17 Slice B — total 256 B-aligned VRAM bytes of the REPACKED
    /// device streams (the `compute_device_layout` span). For
    /// [`ModelWeightBindings::from_upload_plan`] this equals the plan's
    /// file-byte `vram_total_bytes`.
    pub total_repacked_vram_bytes: u64,
    /// Wave 17 Slice B — per-entry device layout keyed by directory index
    /// (empty for the plan-only route). Backs
    /// [`ModelWeightBindings::device_offset_for`].
    pub device_layout: HashMap<usize, DevicePlacementInfo>,
    /// Wave 24B — per-expert device stride (bytes) of the routed
    /// gate_up family (layer 0, kept for backwards compatibility).
    pub moe_gate_up_stride_bytes: u64,
    /// Wave 24B — per-expert device stride (bytes) of the routed
    /// down family (layer 0, kept for backwards compatibility).
    pub moe_down_stride_bytes: u64,
    /// Per-layer routed `ffn_gate_up_exps` expert stride in bytes (supports
    /// per-layer mixed-precision `TrellisU4` / `AffineI8Bf16` MoE).
    pub moe_gate_up_layer_strides: Vec<u64>,
    /// Per-layer routed `ffn_down_exps` expert stride in bytes (supports
    /// per-layer mixed-precision `TrellisU4` / `AffineI8Bf16` MoE).
    pub moe_down_layer_strides: Vec<u64>,
}

impl ModelWeightBindings {
    /// Walk `plan.placements` and resolve exact VRAM device addresses for
    /// every weight the decode tape touches: `n_layers` trunk layers,
    /// `embed_tokens`, `lm_head`, and the container's DFlash2 drafter
    /// layers. Reports `resolved_experts` and `resolved_layers` and fails
    /// on a missing placement, a non-VRAM tier, a misaligned offset, or an
    /// overlap (the plan's invariants are re-verified, not trusted).
    ///
    /// This is the plan-only (file-byte offset) route: `scale_addrs` and
    /// `device_layout` stay empty and `total_repacked_vram_bytes` equals
    /// the plan's `vram_total_bytes`. 100% backwards compatible.
    pub fn from_upload_plan(
        plan: &WeightUploadPlan,
        vram_base: u64,
        n_layers: usize,
    ) -> Result<Self, BindingsError> {
        Self::resolve_impl(plan, vram_base, n_layers, None)
    }

    /// Wave 17 Slice B — resolve the same bindings over the REPACKED device
    /// layout: [`compute_device_layout`] lays every `VramResident`
    /// placement out by its [`DevicePlaneLayout.device_bytes`] (the plan's
    /// file-byte offsets are NOT reused — a repacked stream can be larger
    /// than its file span), then every entry with a companion scale table
    /// records `codes_addr -> codes_addr + layout.scales_offset` in
    /// [`ModelWeightBindings::scale_addrs`]. `total_repacked_vram_bytes`
    /// carries the total aligned device span.
    pub fn from_upload_plan_with_rad(
        plan: &WeightUploadPlan,
        rad: &RadContainer,
        vram_base: u64,
        n_layers: usize,
    ) -> Result<Self, BindingsError> {
        let (entries, total) = compute_device_layout(rad, plan)?;
        let device_layout: HashMap<usize, DevicePlacementInfo> =
            entries.iter().map(|e| (e.entry_idx, *e)).collect();
        if device_layout.len() != entries.len() {
            return Err(BindingsError::Invariant(
                "duplicate entry_idx in the device layout".to_owned(),
            ));
        }
        let mut b = Self::resolve_impl(plan, vram_base, n_layers, Some(&device_layout))?;
        for e in &entries {
            let codes_addr = vram_base + e.device_offset + e.layout.codes_offset;
            b.encoding_kinds.insert(codes_addr, e.layout.encoding_kind);
            if let Some(so) = e.layout.scales_offset {
                let scales_addr = vram_base + e.device_offset + so;
                if scales_addr + e.layout.scales_bytes > vram_base + e.device_offset + e.layout.device_bytes {
                    return Err(BindingsError::Invariant(format!(
                        "entry {}: scale table [{scales_addr:#x}, +{} B] leaves the device stream",
                        e.entry_idx, e.layout.scales_bytes
                    )));
                }
                b.scale_addrs.insert(codes_addr, scales_addr);
            }
        }
        let (gdn_i8, qsa_i8) = b.validate_and_resolve_trunk_encodings()?;
        let (moe_gu_mask, moe_dn_mask) = b.validate_and_resolve_moe_encodings()?;
        b.gdn_in_proj_affine_i8 = gdn_i8;
        b.qsa_qg_proj_affine_i8 = qsa_i8;
        b.moe_gate_up_i8_mask = moe_gu_mask;
        b.moe_down_i8_mask = moe_dn_mask;
        b.total_repacked_vram_bytes = total;
        b.device_layout = device_layout;
        Ok(b)
    }

    /// Look up the `.rad` encoding kind bound to `codes_addr`.
    pub fn encoding_kind_for(&self, codes_addr: u64) -> Option<EncodingKind> {
        self.encoding_kinds.get(&codes_addr).copied()
    }

    /// Per-layer routed `ffn_gate_up_exps` expert stride in bytes.
    pub fn moe_gate_up_stride_for_layer(&self, layer: usize) -> u64 {
        self.moe_gate_up_layer_strides
            .get(layer)
            .copied()
            .unwrap_or(self.moe_gate_up_stride_bytes)
    }

    /// Per-layer routed `ffn_down_exps` expert stride in bytes.
    pub fn moe_down_stride_for_layer(&self, layer: usize) -> u64 {
        self.moe_down_layer_strides
            .get(layer)
            .copied()
            .unwrap_or(self.moe_down_stride_bytes)
    }

    /// True when layer `layer` uses `AffineI8Bf16` for either routed `gate_up`
    /// or routed `down` MoE experts.
    pub fn layer_uses_i8_moe(&self, layer: usize) -> bool {
        layer < 64 && ((((self.moe_gate_up_i8_mask | self.moe_down_i8_mask) >> layer) & 1) != 0)
    }

    /// Fail-closed validation of per-layer routed MoE expert encodings and
    /// resolution of `(moe_gate_up_i8_mask, moe_down_i8_mask)`.
    ///
    /// Within each layer, all routed `gate_up` experts must share one supported
    /// encoding (`TrellisU4` or `AffineI8Bf16`), and all routed `down` experts
    /// must share one supported encoding (`TrellisU4` or `AffineI8Bf16`).
    /// Different layers may mix `TrellisU4` and `AffineI8Bf16` independently.
    pub fn validate_and_resolve_moe_encodings(&self) -> Result<(u64, u64), BindingsError> {
        if self.encoding_kinds.is_empty() || self.n_experts_per_layer == 0 {
            return Ok((0, 0));
        }
        let n_layers = self.layers.len();
        let n_exp = self.n_experts_per_layer;
        let mut gu_mask = 0u64;
        let mut dn_mask = 0u64;
        let mut expert_cursor = 0usize;

        for l in 0..n_layers {
            let mut layer_gu: Option<EncodingKind> = None;
            let mut layer_dn: Option<EncodingKind> = None;
            if self.layers[l].moe_gate_up_base == 0 {
                continue;
            }
            let base = expert_cursor;
            expert_cursor += n_exp;
            for e in 0..n_exp {
                if let Some(&addr) = self.routed_gate_up_experts.get(base + e)
                    && let Some(kind) = self.encoding_kind_for(addr)
                {
                    if !matches!(kind, EncodingKind::TrellisU4 | EncodingKind::AffineI8Bf16) {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} routed gate_up expert #{e}: expected TrellisU4 or AffineI8Bf16 encoding, found {kind:?}"
                        )));
                    }
                    if let Some(prev) = layer_gu {
                        if prev != kind {
                            return Err(BindingsError::Invariant(format!(
                                "layer {l} routed gate_up expert #{e}: mixed encodings within layer ({prev:?} vs {kind:?})"
                            )));
                        }
                    } else {
                        layer_gu = Some(kind);
                    }
                }
                if let Some(&addr) = self.routed_down_experts.get(base + e)
                    && let Some(kind) = self.encoding_kind_for(addr)
                {
                    if !matches!(kind, EncodingKind::TrellisU4 | EncodingKind::AffineI8Bf16) {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} routed down expert #{e}: expected TrellisU4 or AffineI8Bf16 encoding, found {kind:?}"
                        )));
                    }
                    if let Some(prev) = layer_dn {
                        if prev != kind {
                            return Err(BindingsError::Invariant(format!(
                                "layer {l} routed down expert #{e}: mixed encodings within layer ({prev:?} vs {kind:?})"
                            )));
                        }
                    } else {
                        layer_dn = Some(kind);
                    }
                }
            }
            if layer_gu == Some(EncodingKind::AffineI8Bf16) {
                if l >= 64 {
                    return Err(BindingsError::Invariant(format!(
                        "layer {l}: AffineI8Bf16 MoE gate_up exceeds 64-layer bitmask limit"
                    )));
                }
                gu_mask |= 1u64 << l;
            }
            if layer_dn == Some(EncodingKind::AffineI8Bf16) {
                if l >= 64 {
                    return Err(BindingsError::Invariant(format!(
                        "layer {l}: AffineI8Bf16 MoE down exceeds 64-layer bitmask limit"
                    )));
                }
                dn_mask |= 1u64 << l;
            }
        }
        Ok((gu_mask, dn_mask))
    }

    /// Fail-closed validation of trunk weight encodings and resolution of
    /// `(gdn_in_proj_affine_i8, qsa_qg_proj_affine_i8)`.
    ///
    /// Rejects mixed or unsupported encodings at load time instead of allowing
    /// the wrong kernel to run silently on mismatched weights.
    pub fn validate_and_resolve_trunk_encodings(&self) -> Result<(bool, bool), BindingsError> {
        if self.encoding_kinds.is_empty() {
            return Ok((false, false));
        }
        let mut gdn_kind: Option<EncodingKind> = None;
        let mut qsa_kind: Option<EncodingKind> = None;

        let check_affine_i8 = |addr: u64, label: &str, layer: usize| -> Result<(), BindingsError> {
            if let Some(kind) = self.encoding_kind_for(addr)
                && kind != EncodingKind::AffineI8Bf16
            {
                return Err(BindingsError::Invariant(format!(
                    "layer {layer} {label}: expected AffineI8Bf16 encoding, found {kind:?}"
                )));
            }
            Ok(())
        };

        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(g) = layer.gdn {
                let kind = self.encoding_kind_for(g.ssm_inz).ok_or_else(|| {
                    BindingsError::Invariant(format!("layer {l} ssm_inz: missing encoding metadata"))
                })?;
                if !matches!(kind, EncodingKind::TrellisU5 | EncodingKind::AffineI8Bf16) {
                    return Err(BindingsError::Invariant(format!(
                        "layer {l} ssm_inz: unsupported encoding {kind:?} (expected TrellisU5 or AffineI8Bf16)"
                    )));
                }
                if let Some(prev) = gdn_kind {
                    if prev != kind {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} ssm_inz: mixed encodings across GDN layers ({prev:?} vs {kind:?})"
                        )));
                    }
                } else {
                    gdn_kind = Some(kind);
                }
                check_affine_i8(g.ssm_out, "ssm_out", l)?;
            }
            if let Some(q) = layer.qsa {
                let kind = self.encoding_kind_for(q.attn_qg).ok_or_else(|| {
                    BindingsError::Invariant(format!("layer {l} attn_qg: missing encoding metadata"))
                })?;
                if !matches!(kind, EncodingKind::TrellisU5 | EncodingKind::AffineI8Bf16) {
                    return Err(BindingsError::Invariant(format!(
                        "layer {l} attn_qg: unsupported encoding {kind:?} (expected TrellisU5 or AffineI8Bf16)"
                    )));
                }
                if let Some(prev) = qsa_kind {
                    if prev != kind {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} attn_qg: mixed encodings across QSA layers ({prev:?} vs {kind:?})"
                        )));
                    }
                } else {
                    qsa_kind = Some(kind);
                }
                check_affine_i8(q.attn_k, "attn_k", l)?;
                check_affine_i8(q.attn_v, "attn_v", l)?;
                check_affine_i8(q.attn_output, "attn_output", l)?;
            }
            check_affine_i8(layer.shared_exp_w, "ffn_gate_up_shexp", l)?;
            check_affine_i8(layer.ffn_down_shexp, "ffn_down_shexp", l)?;
        }
        if let Some(kind) = self.encoding_kind_for(self.lm_head)
            && kind != EncodingKind::AffineI8Bf16
        {
            return Err(BindingsError::Invariant(format!(
                "output.weight: expected AffineI8Bf16 encoding, found {kind:?}"
            )));
        }
        let _ = self.validate_and_resolve_moe_encodings()?;
        Ok((
            gdn_kind == Some(EncodingKind::AffineI8Bf16),
            qsa_kind == Some(EncodingKind::AffineI8Bf16),
        ))
    }

    /// The EXACT VRAM scale-table address bound to a codes address
    /// (Wave 17 Slice B); `None` when the tensor has no companion scale
    /// plane or the bindings came from the plan-only route.
    pub fn scale_addr_for(&self, codes_addr: u64) -> Option<u64> {
        self.scale_addrs.get(&codes_addr).copied()
    }

    /// The bound scale-table address for `codes_addr`, or `fallback` when
    /// no binding exists (Wave 17 Slice B). `pack_phase_args` uses this to
    /// pass the exact scale plane when the `.rad` bindings carry one and
    /// the legacy same-block base otherwise.
    pub fn scale_addr_or_fallback(&self, codes_addr: u64, fallback: u64) -> u64 {
        self.scale_addr_for(codes_addr).unwrap_or(fallback)
    }

    /// Wave 17 Slice B — the device-stream offset of one directory entry
    /// inside the weight region (`None` on the plan-only route).
    pub fn device_offset_for(&self, entry_idx: usize) -> Option<u64> {
        self.device_layout.get(&entry_idx).map(|d| d.device_offset)
    }

    /// Shared resolution body. With `dev` present, addresses use the
    /// repacked device offsets and the plan's file-byte invariants are
    /// skipped (the device layout re-establishes alignment and
    /// zero-overlap by construction).
    fn resolve_impl(
        plan: &WeightUploadPlan,
        vram_base: u64,
        n_layers: usize,
        dev: Option<&HashMap<usize, DevicePlacementInfo>>,
    ) -> Result<Self, BindingsError> {
        // Index the VRAM-resident placements by name; duplicates and
        // non-resident tiers are reported, never silently skipped.
        let mut by_name: HashMap<&str, &WeightPlacement> =
            HashMap::with_capacity(plan.placements.len());
        for p in &plan.placements {
            if p.tier != MappingTier::VramResident {
                continue;
            }
            if by_name.insert(p.name.as_str(), p).is_some() {
                return Err(BindingsError::Invariant(format!(
                    "duplicate placement name {}",
                    p.name
                )));
            }
        }
        // The offset of record: the repacked device offset (Wave 17) or the
        // plan's file-byte VRAM offset (the backwards-compatible route).
        let offset_of = |p: &WeightPlacement| -> Result<u64, BindingsError> {
            match dev {
                Some(map) => map
                    .get(&p.entry_idx)
                    .map(|d| d.device_offset)
                    .ok_or_else(|| BindingsError::NoVramOffset(p.name.clone())),
                None => p
                    .vram_offset
                    .ok_or_else(|| BindingsError::NoVramOffset(p.name.clone())),
            }
        };
        let resolve = |name: &str| -> Result<u64, BindingsError> {
            let p = by_name
                .get(name)
                .ok_or_else(|| BindingsError::MissingPlacement(name.to_owned()))?;
            Ok(vram_base + offset_of(p)?)
        };
        // Per-layer resolution with a placement-layer cross-check (Wave 10
        // Slice B): the live `.rad` records the Hyper-Connection and PLE
        // entries with `placement.layer == -1`, so the layer of record is
        // the `blk.<N>.` name prefix — parse it back out and require it to
        // match the requested layer. A non-negative placement layer must
        // equal the requested layer (a mislabeled plan is an invariant
        // error, never a silent misbind).
        let resolve_layered = |name: &str, expect_layer: i32| -> Result<u64, BindingsError> {
            let p = by_name
                .get(name)
                .ok_or_else(|| BindingsError::MissingPlacement(name.to_owned()))?;
            if p.layer < 0 {
                let parsed = name
                    .strip_prefix("blk.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|n| n.parse::<i32>().ok());
                if parsed != Some(expect_layer) {
                    return Err(BindingsError::Invariant(format!(
                        "{name}: negative placement layer {} but the blk.<N>. prefix parses to {parsed:?}, expected {expect_layer}",
                        p.layer
                    )));
                }
            } else if p.layer != expect_layer {
                return Err(BindingsError::Invariant(format!(
                    "{name}: placement layer {} != requested layer {expect_layer}",
                    p.layer
                )));
            }
            Ok(vram_base + offset_of(p)?)
        };

        // --- Re-verify the plan invariants before resolving anything. ---
        // The Wave 17 device route re-establishes alignment and
        // zero-overlap on the repacked streams (compute_device_layout),
        // so the plan's file-byte spans are not the contract there.
        if dev.is_none() {
            Self::verify_plan_invariants(plan)?;
        }

        // --- 40 trunk layers: the complete Wave 10 Slice B tensor set. ---
        let mut layers: Vec<LayerWeightAddrs> = Vec::with_capacity(n_layers);
        let mut routed_gate_up_experts: Vec<u64> = Vec::new();
        let mut routed_down_experts: Vec<u64> = Vec::new();
        let mut moe_gate_up_layer_strides: Vec<u64> = Vec::with_capacity(n_layers);
        let mut moe_down_layer_strides: Vec<u64> = Vec::with_capacity(n_layers);
        let mut n_experts_per_layer: Option<usize> = None;
        for l in 0..n_layers {
            let qsa = l % 4 == 3; // the pinned Qwen4-35B-A3B schedule (model.rs)
            let attn_name = if qsa {
                format!("blk.{l}.attn_qg.weight")
            } else {
                format!("blk.{l}.ssm_inz.weight")
            };
            // Wave 25B: a FILTERED plan (the exact-layer trace carries only
            // blk.0.* + blk.3.* + the tail globals) resolves every absent
            // layer to the default addrs instead of failing the binding.
            // The traced layers keep the full resolution below.
            if !by_name.contains_key(attn_name.as_str())
                || !by_name.contains_key(format!("blk.{l}.attn_hc_inject.weight").as_str())
            {
                layers.push(LayerWeightAddrs {
                    layer: l,
                    ..Default::default()
                });
                moe_gate_up_layer_strides.push(TRELLIS_U4_GU_STRIDE_FALLBACK);
                moe_down_layer_strides.push(TRELLIS_U4_DN_STRIDE_FALLBACK);
                continue;
            }
            let hc_alpha = resolve_layered(&format!("blk.{l}.attn_hc_inject.weight"), l as i32)?;
            let norm_w = resolve_layered(&format!("blk.{l}.attn_hc_norm.weight"), l as i32)?;
            let attn_or_gdn_w = resolve_layered(&attn_name, l as i32)?;
            let router_w = resolve_layered(&format!("blk.{l}.ffn_gate_inp.weight"), l as i32)?;
            let moe_gate_up_base =
                resolve_layered(&format!("blk.{l}.ffn_gate_up_exps.0.weight"), l as i32)?;
            let moe_down_base =
                resolve_layered(&format!("blk.{l}.ffn_down_exps.0.weight"), l as i32)?;
            let shared_exp_w =
                resolve_layered(&format!("blk.{l}.ffn_gate_up_shexp.weight"), l as i32)?;
            // Routed experts: probe the contiguous `ffn_{gate_up,down}_exps.E`
            // run from E = 0; every layer must carry the same count (the
            // flat `routed_*_experts` layout depends on it).
            let mut n_e = 0usize;
            while by_name.contains_key(format!("blk.{l}.ffn_gate_up_exps.{n_e}.weight").as_str()) {
                n_e += 1;
            }
            // Wave 25B: the expert-count invariant compares only the layers
            // that CARRY routed experts (a filtered plan's absent layers
            // resolve to n_e = 0 and are skipped).
            if n_e > 0 {
                match n_experts_per_layer {
                    None => n_experts_per_layer = Some(n_e),
                    Some(prev) if prev != n_e => {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} carries {n_e} routed experts, layer 0 carries {prev}"
                        )));
                    }
                    Some(_) => {}
                }
            }
            let mut gate_up_addrs = Vec::with_capacity(n_e);
            let mut down_addrs = Vec::with_capacity(n_e);
            for e in 0..n_e {
                gate_up_addrs.push(resolve_layered(
                    &format!("blk.{l}.ffn_gate_up_exps.{e}.weight"),
                    l as i32,
                )?);
                down_addrs.push(resolve_layered(
                    &format!("blk.{l}.ffn_down_exps.{e}.weight"),
                    l as i32,
                )?);
            }
            if n_e >= 2 {
                let gu_s = gate_up_addrs[1] - gate_up_addrs[0];
                let dn_s = down_addrs[1] - down_addrs[0];
                for e in 2..n_e {
                    if gate_up_addrs[e] - gate_up_addrs[e - 1] != gu_s {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} routed gate_up expert #{e}: non-uniform device stride"
                        )));
                    }
                    if down_addrs[e] - down_addrs[e - 1] != dn_s {
                        return Err(BindingsError::Invariant(format!(
                            "layer {l} routed down expert #{e}: non-uniform device stride"
                        )));
                    }
                }
                moe_gate_up_layer_strides.push(gu_s);
                moe_down_layer_strides.push(dn_s);
            } else {
                moe_gate_up_layer_strides.push(TRELLIS_U4_GU_STRIDE_FALLBACK);
                moe_down_layer_strides.push(TRELLIS_U4_DN_STRIDE_FALLBACK);
            }
            routed_gate_up_experts.extend(gate_up_addrs);
            routed_down_experts.extend(down_addrs);
            // The GDN / QSA blocks of the pinned schedule (model.rs).
            let gdn = if qsa {
                None
            } else {
                Some(GdnAddrs {
                    ssm_inz: attn_or_gdn_w,
                    ssm_ab: resolve_layered(&format!("blk.{l}.ssm_ab.weight"), l as i32)?,
                    ssm_conv1d: resolve_layered(&format!("blk.{l}.ssm_conv1d.weight"), l as i32)?,
                    ssm_a_log: resolve_layered(&format!("blk.{l}.ssm_a_log"), l as i32)?,
                    ssm_dt_bias: resolve_layered(&format!("blk.{l}.ssm_dt.bias"), l as i32)?,
                    ssm_norm: resolve_layered(&format!("blk.{l}.ssm_norm.weight"), l as i32)?,
                    ssm_out: resolve_layered(&format!("blk.{l}.ssm_out.weight"), l as i32)?,
                })
            };
            let qsa_addrs = if qsa {
                Some(QsaAddrs {
                    attn_qg: attn_or_gdn_w,
                    attn_k: resolve_layered(&format!("blk.{l}.attn_k.weight"), l as i32)?,
                    attn_v: resolve_layered(&format!("blk.{l}.attn_v.weight"), l as i32)?,
                    attn_output: resolve_layered(&format!("blk.{l}.attn_output.weight"), l as i32)?,
                    attn_q_norm: resolve_layered(&format!("blk.{l}.attn_q_norm.weight"), l as i32)?,
                    attn_k_norm: resolve_layered(&format!("blk.{l}.attn_k_norm.weight"), l as i32)?,
                    qsa_qk: resolve_layered(&format!("blk.{l}.qsa_qk.weight"), l as i32)?,
                    qsa_q_norm: resolve_layered(&format!("blk.{l}.qsa_q_norm.weight"), l as i32)?,
                    qsa_k_norm: resolve_layered(&format!("blk.{l}.qsa_k_norm.weight"), l as i32)?,
                })
            } else {
                None
            };
            layers.push(LayerWeightAddrs {
                layer: l,
                hc_alpha,
                norm_w,
                attn_or_gdn_w,
                router_w,
                moe_gate_up_base,
                moe_down_base,
                shared_exp_w,
                // PLE lives on layer 1 (the injection H2D layer, ADR 0002);
                // other layers carry no PLE projection. The live `.rad`
                // records the PLE entries with `placement.layer == -1`;
                // the name prefix carries the layer of record. Wave 25B:
                // resolve only when the placement is present (a filtered
                // plan may drop blk.1.ple_value.weight).
                ple_proj_w: if l == 1 && by_name.contains_key("blk.1.ple_value.weight") {
                    Some(resolve_layered("blk.1.ple_value.weight", 1)?)
                } else {
                    None
                },
                hc: HcAddrs {
                    attn_hc_down: resolve_layered(&format!("blk.{l}.attn_hc_down.weight"), l as i32)?,
                    attn_hc_inject: hc_alpha,
                    attn_hc_norm: norm_w,
                    attn_hc_up: resolve_layered(&format!("blk.{l}.attn_hc_up.weight"), l as i32)?,
                    ffn_hc_down: resolve_layered(&format!("blk.{l}.ffn_hc_down.weight"), l as i32)?,
                    ffn_hc_inject: resolve_layered(&format!("blk.{l}.ffn_hc_inject.weight"), l as i32)?,
                    ffn_hc_norm: resolve_layered(&format!("blk.{l}.ffn_hc_norm.weight"), l as i32)?,
                    ffn_hc_up: resolve_layered(&format!("blk.{l}.ffn_hc_up.weight"), l as i32)?,
                },
                ffn_down_shexp: resolve_layered(&format!("blk.{l}.ffn_down_shexp.weight"), l as i32)?,
                ffn_gate_shexp: resolve_layered(&format!("blk.{l}.ffn_gate_shexp.weight"), l as i32)?,
                gdn,
                qsa: qsa_addrs,
            });
        }
        let n_experts_per_layer = n_experts_per_layer.unwrap_or(0);
        let moe_gate_up_stride_bytes = moe_gate_up_layer_strides
            .first()
            .copied()
            .unwrap_or(TRELLIS_U4_GU_STRIDE_FALLBACK);
        let moe_down_stride_bytes = moe_down_layer_strides
            .first()
            .copied()
            .unwrap_or(TRELLIS_U4_DN_STRIDE_FALLBACK);

        // --- Embedding + LM head + output HC globals. ---
        let embed_tokens = resolve("token_embd.weight")?;
        let lm_head = resolve("output.weight")?;
        let output_hc_norm = resolve("output_hc_norm.weight")?;
        let output_hc_up = resolve("output_hc_up.weight")?;
        let output_hc_down = resolve("output_hc_down.weight")?;

        // --- DFlash2 drafter block (5 layers on the real container). ---
        let dflash_present = plan.placements.iter().any(|p| p.name.starts_with("dflash."));
        let mut dflash_layers: Vec<DflashLayerAddrs> = Vec::new();
        let (dflash_fc, dflash_draft_head, dflash_sel_proj) = if dflash_present {
            let n_dflash = plan
                .placements
                .iter()
                .filter(|p| {
                    p.name
                        .strip_prefix("dflash.blk.")
                        .map_or(false, |rest| rest.starts_with(|c: char| c.is_ascii_digit()))
                })
                .count()
                / 14; // 14 entries per drafter layer (attn x10 + ffn x4)
            for d in 0..n_dflash {
                let n = |suffix: &str| format!("dflash.blk.{d}.{suffix}");
                dflash_layers.push(DflashLayerAddrs {
                    layer: d,
                    attn_q: resolve(&n("attn_q.weight"))?,
                    attn_k: resolve(&n("attn_k.weight"))?,
                    attn_v: resolve(&n("attn_v.weight"))?,
                    attn_output: resolve(&n("attn_output.weight"))?,
                    attn_norm: resolve(&n("attn_norm.weight"))?,
                    attn_q_norm: resolve(&n("attn_q_norm.weight"))?,
                    attn_k_norm: resolve(&n("attn_k_norm.weight"))?,
                    ffn_gate_up: resolve(&n("ffn_gate_up.weight"))?,
                    ffn_down: resolve(&n("ffn_down.weight"))?,
                    ffn_norm: resolve(&n("ffn_norm.weight"))?,
                    attn_conv_proj: resolve(&n("attn_conv_proj.weight"))?,
                    attn_conv_base: resolve(&n("attn_conv_base"))?,
                    ffn_conv_proj: resolve(&n("ffn_conv_proj.weight"))?,
                    ffn_conv_base: resolve(&n("ffn_conv_base"))?,
                });
            }
            (
                resolve("dflash.fc.weight")?,
                resolve("dflash.draft_head.weight")?,
                resolve("dflash.sel_proj.weight")?,
            )
        } else {
            (0, 0, 0)
        };

        // --- Wave 27A: the Layer-1 PLE weight planes (optional: a
        // filtered plan may drop the blk.1.ple_* entries; the live
        // container keeps them VramResident, and the live `.rad` records
        // them with placement.layer == -1 — the blk.<N>. name prefix
        // carries the layer of record, exactly like ple_proj_w above). ---
        let ple = if by_name.contains_key("blk.1.ple_key.weight") {
            Some(PleWeightAddrs {
                key_w: resolve_layered("blk.1.ple_key.weight", 1)?,
                value_w: resolve_layered("blk.1.ple_value.weight", 1)?,
                norm_key: resolve_layered("blk.1.ple_norm_key.weight", 1)?,
                norm_query: resolve_layered("blk.1.ple_norm_query.weight", 1)?,
                norm_conv: resolve_layered("blk.1.ple_norm_conv.weight", 1)?,
                conv_w: resolve_layered("blk.1.ple_conv.weight", 1)?,
            })
        } else {
            None
        };

        let resolved_experts = plan.distinct_routed_experts();
        Ok(Self {
            vram_base,
            resolved_layers: layers.len(),
            layers,
            embed_tokens,
            lm_head,
            dflash_fc,
            dflash_draft_head,
            dflash_sel_proj,
            dflash_layers,
            resolved_experts,
            routed_gate_up_experts,
            routed_down_experts,
            n_experts_per_layer,
            output_hc_norm,
            output_hc_up,
            output_hc_down,
            ple,
            // Plan-only route defaults; from_upload_plan_with_rad replaces
            // all three with the repacked device layout.
            scale_addrs: HashMap::new(),
            encoding_kinds: HashMap::new(),
            gdn_in_proj_affine_i8: false,
            qsa_qg_proj_affine_i8: false,
            moe_gate_up_i8_mask: 0,
            moe_down_i8_mask: 0,
            total_repacked_vram_bytes: plan.vram_total_bytes,
            device_layout: HashMap::new(),
            moe_gate_up_stride_bytes,
            moe_down_stride_bytes,
            moe_gate_up_layer_strides,
            moe_down_layer_strides,
        })
    }

    /// Re-verify the upload plan's placement invariants: every VRAM offset
    /// is 256 B aligned and placed spans never overlap. Returns the total
    /// aligned span (the plan's `vram_total_bytes`).
    pub fn verify_plan_invariants(plan: &WeightUploadPlan) -> Result<u64, BindingsError> {
        let align = VRAM_ALIGN as usize;
        let mut placed: Vec<(&str, u64, u64)> = Vec::new();
        for p in &plan.placements {
            if let Some(off) = p.vram_offset {
                if off as usize % align != 0 {
                    return Err(BindingsError::Invariant(format!(
                        "{} misaligned: offset {off} not a multiple of {align}",
                        p.name
                    )));
                }
                placed.push((p.name.as_str(), off, p.bytes));
            }
        }
        placed.sort_by_key(|&(_, off, _)| off);
        let mut prev_end = 0u64;
        for (name, off, bytes) in &placed {
            if *off < prev_end {
                return Err(BindingsError::Invariant(format!(
                    "overlap at {name}: offset {off} before previous end {prev_end}"
                )));
            }
            prev_end = off + bytes;
        }
        let aligned_total = prev_end.div_ceil(VRAM_ALIGN as u64) * VRAM_ALIGN;
        if aligned_total != plan.vram_total_bytes {
            return Err(BindingsError::Invariant(format!(
                "aligned span {aligned_total} != plan vram_total_bytes {}",
                plan.vram_total_bytes
            )));
        }
        Ok(aligned_total)
    }

    /// Device address of routed expert `(layer, expert)`'s gate_up plane
    /// (`blk.<layer>.ffn_gate_up_exps.<expert>.weight`); `None` when the
    /// pair is out of range (Wave 10 Slice B).
    pub fn routed_gate_up_expert(&self, layer: usize, expert: usize) -> Option<u64> {
        let n = self.n_experts_per_layer;
        if layer >= self.layers.len() || expert >= n {
            return None;
        }
        self.routed_gate_up_experts.get(layer * n + expert).copied()
    }

    /// Device address of routed expert `(layer, expert)`'s down plane
    /// (`blk.<layer>.ffn_down_exps.<expert>.weight`); `None` when the pair
    /// is out of range (Wave 10 Slice B).
    pub fn routed_down_expert(&self, layer: usize, expert: usize) -> Option<u64> {
        let n = self.n_experts_per_layer;
        if layer >= self.layers.len() || expert >= n {
            return None;
        }
        self.routed_down_experts.get(layer * n + expert).copied()
    }

    /// Prove the COMPLETE trunk binding (Wave 10 Slice B): every trunk
    /// layer carries non-zero Hyper-Connection (8 planes), shared-expert
    /// (3 planes), router and `n_experts_per_layer` routed-expert
    /// gate_up/down addresses; every GDN layer (`layer % 4 != 3`) carries
    /// its 7 `ssm_*` planes; every QSA layer (`layer % 4 == 3`) carries
    /// its 6 `attn_*` + 3 `qsa_*` planes; and the global `token_embd`,
    /// `output`, `output_hc_norm` and `output_hc_up` are non-zero. Every
    /// address must also sit above `vram_base` and be 256 B aligned.
    /// Returns `Ok(())` on the live 40-layer container.
    pub fn verify_all_trunk_weights_bound(&self) -> Result<(), BindingsError> {
        let bad = |msg: String| BindingsError::Invariant(msg);
        let check = |addr: u64, what: &str| -> Result<(), BindingsError> {
            if addr == 0 {
                return Err(bad(format!("{what}: zero address")));
            }
            if addr < self.vram_base {
                return Err(bad(format!(
                    "{what}: {addr:#x} below the arena base {:x}",
                    self.vram_base
                )));
            }
            if addr as usize % VRAM_ALIGN as usize != 0 {
                return Err(bad(format!("{what}: {addr:#x} not 256 B aligned")));
            }
            Ok(())
        };
        if self.layers.is_empty() {
            return Err(bad("no trunk layers bound".to_owned()));
        }
        for entry in &self.layers {
            let l = entry.layer;
            check(entry.hc_alpha, &format!("layer {l} hc_alpha"))?;
            check(entry.norm_w, &format!("layer {l} norm_w"))?;
            check(entry.attn_or_gdn_w, &format!("layer {l} attn_or_gdn_w"))?;
            check(entry.router_w, &format!("layer {l} router_w"))?;
            check(entry.moe_gate_up_base, &format!("layer {l} moe_gate_up_base"))?;
            check(entry.moe_down_base, &format!("layer {l} moe_down_base"))?;
            check(entry.shared_exp_w, &format!("layer {l} shared_exp_w"))?;
            check(entry.ffn_down_shexp, &format!("layer {l} ffn_down_shexp"))?;
            check(entry.ffn_gate_shexp, &format!("layer {l} ffn_gate_shexp"))?;
            // Hyper-Connection: all 8 planes.
            let hc = entry.hc;
            for (what, addr) in [
                ("attn_hc_down", hc.attn_hc_down),
                ("attn_hc_inject", hc.attn_hc_inject),
                ("attn_hc_norm", hc.attn_hc_norm),
                ("attn_hc_up", hc.attn_hc_up),
                ("ffn_hc_down", hc.ffn_hc_down),
                ("ffn_hc_inject", hc.ffn_hc_inject),
                ("ffn_hc_norm", hc.ffn_hc_norm),
                ("ffn_hc_up", hc.ffn_hc_up),
            ] {
                check(addr, &format!("layer {l} hc.{what}"))?;
            }
            // Routed experts: the full per-layer run.
            let n = self.n_experts_per_layer;
            if n == 0 {
                return Err(bad(format!("layer {l}: no routed experts bound")));
            }
            for e in 0..n {
                let gu = self
                    .routed_gate_up_expert(l, e)
                    .ok_or_else(|| bad(format!("layer {l} expert {e}: gate_up address missing")))?;
                let dn = self
                    .routed_down_expert(l, e)
                    .ok_or_else(|| bad(format!("layer {l} expert {e}: down address missing")))?;
                check(gu, &format!("layer {l} expert {e} gate_up"))?;
                check(dn, &format!("layer {l} expert {e} down"))?;
            }
            // The kind-specific block of the pinned schedule.
            if l % 4 == 3 {
                let q = entry.qsa.ok_or_else(|| bad(format!("layer {l}: QSA block missing")))?;
                for (what, addr) in [
                    ("attn_qg", q.attn_qg),
                    ("attn_k", q.attn_k),
                    ("attn_v", q.attn_v),
                    ("attn_output", q.attn_output),
                    ("attn_q_norm", q.attn_q_norm),
                    ("attn_k_norm", q.attn_k_norm),
                    ("qsa_qk", q.qsa_qk),
                    ("qsa_q_norm", q.qsa_q_norm),
                    ("qsa_k_norm", q.qsa_k_norm),
                ] {
                    check(addr, &format!("layer {l} qsa.{what}"))?;
                }
            } else {
                let g = entry.gdn.ok_or_else(|| bad(format!("layer {l}: GDN block missing")))?;
                for (what, addr) in [
                    ("ssm_inz", g.ssm_inz),
                    ("ssm_ab", g.ssm_ab),
                    ("ssm_conv1d", g.ssm_conv1d),
                    ("ssm_a_log", g.ssm_a_log),
                    ("ssm_dt_bias", g.ssm_dt_bias),
                    ("ssm_norm", g.ssm_norm),
                    ("ssm_out", g.ssm_out),
                ] {
                    check(addr, &format!("layer {l} gdn.{what}"))?;
                }
            }
        }
        // Global output / embedding planes.
        check(self.embed_tokens, "token_embd")?;
        check(self.lm_head, "output")?;
        check(self.output_hc_norm, "output_hc_norm")?;
        check(self.output_hc_up, "output_hc_up")?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ActivationScratchLayout
// ---------------------------------------------------------------------------

/// Carve seam over the two arena types: [`VramArenaPlanner`] (standalone,
/// the unit-test route) and [`VramArena`] (the live-backend route). Both
/// round alignment UP and enforce the freeze contract identically.
pub trait ScratchCarver {
    /// Carve `bytes` aligned to `align` (the carver enforces its 256 B floor).
    fn carve_scratch_bytes(&mut self, bytes: usize, align: usize) -> Result<VramSlice, HalError>;
    /// Carve `count` f32 elements (rounded to 16-float multiples).
    fn carve_scratch_f32(&mut self, count: usize) -> Result<VramSlice, HalError>;
}

impl ScratchCarver for VramArenaPlanner {
    fn carve_scratch_bytes(&mut self, bytes: usize, align: usize) -> Result<VramSlice, HalError> {
        self.carve_bytes(bytes, align)
    }
    fn carve_scratch_f32(&mut self, count: usize) -> Result<VramSlice, HalError> {
        self.carve_f32(count)
    }
}

impl ScratchCarver for VramArena {
    fn carve_scratch_bytes(&mut self, bytes: usize, align: usize) -> Result<VramSlice, HalError> {
        self.carve_bytes(bytes, align)
    }
    fn carve_scratch_f32(&mut self, count: usize) -> Result<VramSlice, HalError> {
        self.carve_f32(count)
    }
}

/// The 37 transient activation planes, carved in fixed order before the
/// arena freeze. Sizes follow the pinned Qwen4-35B-A3B kernel signatures
/// (`kernels/hip/gfx1201/*.hip`) with `T = max_t` scheduled rows:
///
/// Wave 18 bounds fixes: `norm_i8` / `norm_scales` carry the FULL
/// `2 * hidden` row (`GdnOutProj` / `QsaOutProj` read `k_dim = 4096`),
/// `moe_mid_i8` / `moe_mid_scales` carry `top_k + 1` slots per token
/// (the shared-expert slot rides `t * top_k`, never the scales plane),
/// and the four new planes (`slot_tok_ids`, `qsa_selected_pages`,
/// `qsa_num_sel_pages`, `dflash_scratch`) feed the MoE token-id plane,
/// the QSA page selection and the DFlash2 verify / `ferrite_step_advance_v1`
/// lanes.
///
/// | plane             | type   | size                                    |
/// |-------------------|--------|-----------------------------------------|
/// | `hc_stream_4x2048`| bf16   | `[T, hc_count, hidden]`                 |
/// | `norm_i8`         | i8     | `[T, 2 * hidden]` FWHT-128 rotated int8 |
/// | `norm_scales`     | f32    | `[T, (2 * hidden) / 128]`               |
/// | `qkv_bf16`        | bf16   | `[T, 2*(n_heads + n_v_heads) * head_dim]` — q / gate / k / v segments |
/// | `gdn_state_ping`  | f32    | `[max(n_v_heads, 32), 128, 128]` state plane 0 (Wave 20 floor) |
/// | `gdn_state_pong`  | f32    | `[max(n_v_heads, 32), 128, 128]` state plane 1 (ping-pong) |
/// | `router_ids`      | i32    | `[T, experts_top_k]`                    |
/// | `router_weights`  | f32    | `[T, experts_top_k]`                    |
/// | `moe_mid_i8`      | i8     | `[T * (top_k + 1), MOE_INTER_DIM]` (shared-expert slot at `T * top_k`) |
/// | `moe_mid_scales`  | f32    | `[T * (top_k + 1), MOE_INTER_DIM / 128]` |
/// | `moe_accum_f32`   | f32    | `[T, hidden]`                           |
/// | `dfsrc_taps`      | bf16   | `[dflash2_layers, T, hidden]`           |
/// | `logits_partial`  | f32    | `[T, 2]` stage-1 max logit + argmax id  |
/// | `lm_head_logits`  | f32    | `[T, n_chunks]` stage-2 partial max logits |
/// | `lm_head_ids`     | i32    | `[T, n_chunks]` stage-2 partial argmax ids |
/// | `grp_exp_ids`     | i32    | `[max_groups]` grouped-MoE expert id per group |
/// | `grp_counts`      | u32    | `[max_groups]` valid slots `1..=16` per group |
/// | `grp_tok_ids`     | i32    | `[max_groups, 16]` token indices |
/// | `grp_out_slots`   | i32    | `[max_groups, 16]` gate_up destination slot indices |
/// | `grp_in_slots`    | i32    | `[max_groups, 16]` down source mid slot indices |
/// | `grp_weights`     | f32    | `[max_groups, 16]` routing weights |
/// | `gdn_conv_ring`   | bf16   | `[3 + max_spec, GDN_CONV_CHANNELS]` conv rollback ring |
/// | `gdn_conv_out`    | bf16   | `[T, GDN_CONV_CHANNELS]` SiLU(conv) output |
/// | `qsa_k_pages`     | i8     | `[max_t, n_kv_heads, 4, 256]` K KV page pool |
/// | `qsa_v_pages`     | i8     | `[max_t, n_kv_heads, 4, 256]` V KV page pool |
/// | `qsa_k_scales`    | f32    | `[max_t, n_kv_heads, 4, 2]` K scales (Tier 3A: sized for the i4r 2-f32-per-slot plane; i8 uses slot index 0) |
/// | `qsa_v_scales`    | f32    | `[max_t, n_kv_heads, 4, 2]` V scales |
/// | `qsa_rope_cos`    | f32    | `[QSA_ROPE_ROWS, 32]` RoPE cos table |
/// | `qsa_rope_sin`    | f32    | `[QSA_ROPE_ROWS, 32]` RoPE sin table |
/// | `qsa_positions`   | u32    | `[T]` per-token context positions |
/// | `qsa_slot_to_page`| u32    | `[T]` paged slot -> page id map |
/// | `slot_tok_ids`    | u32    | `[T * top_k]` MoE slot -> token id (pre-populated `[0xK, 1xK, ...]`) |
/// | `qsa_selected_pages` | u32 | `[T, 512]` QSA page selection (zeroed -> page 0) |
/// | `qsa_num_sel_pages`  | u32 | `[T]` selected-page count (initialized to 1) |
/// | `dflash_scratch`     | u8  | `4096` B — 16 x 256 B lanes for DFlash2 verify + step advance |
/// | `lora_side_branch`   | u32/f32 | Tier 2 LoRA working set: `[LORA_MAX_STEPS, 8]` descriptor slots + A_rot / B_rot / x_rot / out_delta regions |
///
/// The six `grp_*` planes (Wave 14 Slice C) are the zero-alloc grouped
/// M=16 MoE descriptors (`ferrite_wmma_moe_grouped.hip` grouping contract),
/// sized for the worst case `max_groups = max_t * MOE_TOP_K`. The GDN
/// conv and QSA KV/RoPE planes feed `ferrite_gdn_conv1d_silu` and
/// `ferrite_qknorm_rope_kv_store_i8` / `_i4r`; the KV pool is sized
/// `max_t` pages (4 slots each) as the startup placeholder — the live
/// paged-KV manager owns growth.
///
/// `n_chunks = vocab_size.div_ceil(32)` (7,753 chunks on the pinned
/// 248,077-word vocab): the `ferrite_lm_head_i8_argmax` /
/// `ferrite_lm_head_w4_vocab` stage-1 kernels write one (max logit, argmax id)
/// pair per 32-word chunk, so only `~62 KiB` per token crosses OCuLink for
/// the Wave 9 Slice C on-host stage-2 reduction.
#[derive(Clone, Debug)]
pub struct ActivationScratchLayout {
    /// `[T, hc_count, hidden]` BF16 residual stream (HC read input).
    pub hc_stream_4x2048: VramSlice,
    /// `[T, 2 * hidden]` int8 FWHT-128 rotated activations (HC read
    /// output; Wave 18: full `2 * hidden` row so the `k_dim = 4096`
    /// `GdnOutProj` / `QsaOutProj` reads never run past the plane).
    pub norm_i8: VramSlice,
    /// `[T, (2 * hidden) / 128]` one f32 scale per 128-K block.
    pub norm_scales: VramSlice,
    /// `[T, (n_kv_heads + 2 * n_v_heads) * head_dim]` BF16 q+gate/k/v.
    pub qkv_bf16: VramSlice,
    /// `[max(n_v_heads, GDN_STATE_MIN_HEADS), 128, 128]` f32 GDN state plane 0.
    pub gdn_state_ping: VramSlice,
    /// `[max(n_v_heads, GDN_STATE_MIN_HEADS), 128, 128]` f32 GDN state
    /// plane 1 (ping-pong).
    pub gdn_state_pong: VramSlice,
    /// `[T, experts_top_k]` i32 routed expert ids.
    pub router_ids: VramSlice,
    /// `[T, experts_top_k]` f32 routed expert weights.
    pub router_weights: VramSlice,
    /// `[T * (top_k + 1), MOE_INTER_DIM]` int8 MoE mid activations
    /// (Wave 18: the shared-expert slot at `T * top_k` gets its own row
    /// instead of overwriting `moe_mid_scales`).
    pub moe_mid_i8: VramSlice,
    /// `[T * (top_k + 1), MOE_INTER_DIM / 128]` f32 mid scales.
    pub moe_mid_scales: VramSlice,
    /// `[T, hidden]` f32 MoE down-projection accumulator.
    pub moe_accum_f32: VramSlice,
    /// `[dflash2_layers, T, hidden]` BF16 DFlash2 tap sources.
    pub dfsrc_taps: VramSlice,
    /// `[T, 2]` f32 stage-1 max logit + argmax vocab id (LM head).
    pub logits_partial: VramSlice,
    /// `[T, n_chunks]` f32 LM head stage-2 partial max logits
    /// (`n_chunks = vocab_size.div_ceil(32)`).
    pub lm_head_logits: VramSlice,
    /// `[T, n_chunks]` i32 LM head stage-2 partial argmax vocab ids.
    pub lm_head_ids: VramSlice,
    /// `[max_groups]` i32 grouped-MoE expert id per group (Wave 14).
    pub grp_exp_ids: VramSlice,
    /// `[max_groups]` u32 valid slots `1..=16` per group.
    pub grp_counts: VramSlice,
    /// `[max_groups, 16]` i32 token indices (gate_up destination).
    pub grp_tok_ids: VramSlice,
    /// `[max_groups, 16]` i32 destination slot indices (gate_up out).
    pub grp_out_slots: VramSlice,
    /// `[max_groups, 16]` i32 source mid slot indices (down).
    pub grp_in_slots: VramSlice,
    /// `[max_groups, 16]` f32 routing weights (down).
    pub grp_weights: VramSlice,
    /// `[3 + max_spec, GDN_CONV_CHANNELS]` BF16 GDN conv rollback ring.
    pub gdn_conv_ring: VramSlice,
    /// `[T, GDN_CONV_CHANNELS]` BF16 SiLU(conv) output.
    pub gdn_conv_out: VramSlice,
    /// `[GDN_CONV_CHANNELS]` f32 zero-filled conv bias (Wave 19: the live
    /// `.rad` carries `blk.N.ssm_dt.bias` as a 64 B plane, but
    /// `ferrite_gdn_conv1d_silu` reads one f32 per channel — 24 KiB. The
    /// dedicated zeroed plane keeps the bias read strictly inside the
    /// scratch and preserves the zero-bias container semantics).
    pub gdn_conv_bias: VramSlice,
    /// `[max_t, n_kv_heads, 4, 256]` i8 QSA K page pool.
    pub qsa_k_pages: VramSlice,
    /// `[max_t, n_kv_heads, 4, 256]` i8 QSA V page pool.
    pub qsa_v_pages: VramSlice,
    /// `[max_t, n_kv_heads, 4]` f32 K per-row scales.
    pub qsa_k_scales: VramSlice,
    /// `[max_t, n_kv_heads, 4]` f32 V per-row scales.
    pub qsa_v_scales: VramSlice,
    /// `[QSA_ROPE_ROWS, 32]` f32 RoPE cos table.
    pub qsa_rope_cos: VramSlice,
    /// `[QSA_ROPE_ROWS, 32]` f32 RoPE sin table.
    pub qsa_rope_sin: VramSlice,
    /// `[T]` u32 per-token context positions (RoPE table row index).
    pub qsa_positions: VramSlice,
    /// `[T]` u32 paged slot -> page id map.
    pub qsa_slot_to_page: VramSlice,
    /// `[T * top_k]` u32 MoE slot -> token id plane (Wave 18; the kernels
    /// take `slot_tok_ids`, never the i32 `router_ids`). Pre-populated
    /// `[0 x top_k, 1 x top_k, ...]` at startup.
    pub slot_tok_ids: VramSlice,
    /// `[T, 512]` i32 QSA selected-page ids (Wave 18; zeroed at startup,
    /// which selects page 0 for every token).
    pub qsa_selected_pages: VramSlice,
    /// `[T]` u32 QSA selected-page counts (Wave 18; initialized to 1).
    pub qsa_num_sel_pages: VramSlice,
    /// `4096` B DFlash2 verify / `ferrite_step_advance_v1` lane scratch
    /// (Wave 18; 16 x 256 B sub-lanes).
    pub dflash_scratch: VramSlice,
    /// Ferrite v0.3 Tier 2 — the LoRA side-branch working set: one
    /// 8-word descriptor slot per plan-tape step ordinal (zero-filled
    /// -> `rank == 0` -> `ferrite_lora_side_branch_v1` is inert) plus
    /// the pre-rotated A_rot / B_rot / x_rot / out_delta regions the
    /// adapter upload path fills for the ACTIVE adapter.
    pub lora_side_branch: VramSlice,
}

impl ActivationScratchLayout {
    /// Carve all 37 transient planes from `carver` in the fixed order of
    /// the table above. Every carve goes through [`ScratchCarver`], so the
    /// 256 B floor and the freeze contract are the carver's, not this
    /// module's. Call before [`VramArena::freeze`]: steady state then
    /// does `0` `hipMalloc`.
    pub fn carve<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
    ) -> Result<Self, HalError> {
        Self::carve_with_options(
            carver,
            cfg,
            max_t,
            ferrite_kv::KvDtype::from_env(),
            lora_enabled_from_env(),
        )
    }

    /// Carve all 37 transient planes with explicit `kv_dtype` and `with_lora`
    /// controls. When `kv_dtype == KvDtype::I8`, `qsa_k_scales`/`qsa_v_scales`
    /// carve 1 f32/slot (2 f32/slot only for `KvDtype::I4R`). When `with_lora`
    /// is `false`, `lora_side_branch` is carved as 0 bytes.
    pub fn carve_with_options<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        kv_dtype: ferrite_kv::KvDtype,
        with_lora: bool,
    ) -> Result<Self, HalError> {
        Self::carve_with_lora_t(carver, cfg, max_t, kv_dtype, with_lora, max_t)
    }

    /// Compact carve for exact paged serve mode: exact execution reads
    /// `ExactScratchLayout` for every trunk activation plane and only touches
    /// `ActivationScratchLayout::lora_side_branch` (+ `gdn_state_ping` head-count
    /// metadata). Carving the 36 unused legacy planes at `t = 1` while sizing
    /// `lora_side_branch` for `lora_max_t` reclaims ~395 MiB VRAM with zero
    /// impact on Live FP8 Micro-TTT or consolidated FP8 LoRA.
    pub fn carve_for_exact_paged<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        kv_dtype: ferrite_kv::KvDtype,
        with_lora: bool,
        lora_max_t: usize,
    ) -> Result<Self, HalError> {
        Self::carve_with_lora_t(carver, cfg, 1, kv_dtype, with_lora, lora_max_t)
    }

    fn carve_with_lora_t<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
        kv_dtype: ferrite_kv::KvDtype,
        with_lora: bool,
        lora_max_t: usize,
    ) -> Result<Self, HalError> {
        let lora_t = lora_max_t.max(1);
        let scale_mult = if kv_dtype == ferrite_kv::KvDtype::I4R {
            2
        } else {
            1
        };
        let hidden = cfg.hidden_size;
        let hc = cfg.hc_count;
        let t = max_t.max(1);
        let top_k = cfg.experts_top_k;
        let n_v = cfg.n_v_heads;
        // Wave 20: the state planes must hold the kernel's V-head count,
        // which is at least GDN_STATE_MIN_HEADS (the live container
        // carries 32; the pinned fallback carries 16).
        let n_v_state = n_v.max(GDN_STATE_MIN_HEADS);
        let head_dim = cfg.head_dim;
        let dflash = cfg.dflash2_layers;
        // Stage-2 LM head partials: one (max logit, argmax id) pair per
        // 32-word vocab chunk (7,753 chunks on the pinned 248,077 vocab).
        let n_chunks = cfg.vocab_size.div_ceil(32);
        // Wave 14 Slice C: worst-case grouped-MoE descriptor capacity —
        // every routed slot its own M=16 group.
        let max_groups = t * MOE_TOP_K;
        let n_kv = cfg.n_kv_heads;

        Ok(Self {
            hc_stream_4x2048: carver.carve_scratch_bytes(t * hc * hidden * 2, 256)?,
            // Wave 18: GdnOutProj / QsaOutProj read k_dim = 2 * hidden,
            // so the i8 activations and their per-128-K scales carry the
            // full 2 * hidden row (never read past the plane).
            norm_i8: carver.carve_scratch_bytes(t * hidden * 2, 256)?,
            norm_scales: carver.carve_scratch_f32(t * ((hidden * 2) / 128))?,
            // q | gate | k | v segments, each [T, 16, 256] BF16: q/gate
            // take the QSA query width (n_heads), k/v the GDN width
            // (n_v_heads >= n_kv_heads on the pinned schedule). The
            // gfx1201_backend.rs packing slices at the same segment width.
            qkv_bf16: carver.carve_scratch_bytes(t * (2 * cfg.n_heads + 2 * n_v) * head_dim * 2, 256)?,
            // Wave 20: carved for max(n_v, GDN_STATE_MIN_HEADS) heads so
            // ferrite_gdn_recurrent_k128_v128 (grid_y = V-head count, 2 MiB
            // per plane at 32 heads) can never write past the slice.
            gdn_state_ping: carver.carve_scratch_f32(n_v_state * 128 * 128)?,
            gdn_state_pong: carver.carve_scratch_f32(n_v_state * 128 * 128)?,
            router_ids: carver.carve_scratch_bytes(t * top_k * 4, 256)?,
            router_weights: carver.carve_scratch_f32(t * top_k)?,
            // Wave 18: top_k routed slots + one shared-expert slot per
            // token (SharedExpGateUp writes at slot t * top_k).
            moe_mid_i8: carver.carve_scratch_bytes(t * (top_k + 1) * MOE_INTER_DIM, 256)?,
            moe_mid_scales: carver
                .carve_scratch_f32(t * (top_k + 1) * (MOE_INTER_DIM / 128))?,
            moe_accum_f32: carver.carve_scratch_f32(t * hidden)?,
            dfsrc_taps: carver.carve_scratch_bytes(dflash * t * hidden * 2, 256)?,
            logits_partial: carver.carve_scratch_f32(t * 2)?,
            lm_head_logits: carver.carve_scratch_f32(t * n_chunks)?,
            lm_head_ids: carver.carve_scratch_bytes(t * n_chunks * 4, 256)?,
            // Wave 14 Slice C: zero-alloc grouped M=16 MoE descriptors
            // (ferrite_wmma_moe_grouped.hip grouping contract).
            grp_exp_ids: carver.carve_scratch_bytes(max_groups * 4, 256)?,
            grp_counts: carver.carve_scratch_bytes(max_groups * 4, 256)?,
            grp_tok_ids: carver.carve_scratch_bytes(max_groups * MOE_TILE_M * 4, 256)?,
            grp_out_slots: carver.carve_scratch_bytes(max_groups * MOE_TILE_M * 4, 256)?,
            grp_in_slots: carver.carve_scratch_bytes(max_groups * MOE_TILE_M * 4, 256)?,
            grp_weights: carver.carve_scratch_f32(max_groups * MOE_TILE_M)?,
            // GDN short conv: rollback ring + this step's SiLU(conv) out.
            gdn_conv_ring: carver.carve_scratch_bytes(
                GDN_CONV_RING_ROWS * GDN_CONV_CHANNELS * 2,
                256,
            )?,
            gdn_conv_out: carver.carve_scratch_bytes(t * GDN_CONV_CHANNELS * 2, 256)?,
            // Wave 19: the zero-filled 24 KiB conv-bias plane (the live
            // `.rad` ssm_dt.bias is only 64 B; the kernel reads 6144 f32).
            gdn_conv_bias: carver.carve_scratch_f32(GDN_CONV_CHANNELS)?,
            // QSA fused QK-norm/RoPE/KV store: page pools (max_t pages x
            // n_kv heads x 4 slots x 256), scales, RoPE tables, maps.
            qsa_k_pages: carver.carve_scratch_bytes(t * n_kv * 4 * 256, 256)?,
            qsa_v_pages: carver.carve_scratch_bytes(t * n_kv * 4 * 256, 256)?,
            // Only double QSA scale slots (2 f32/slot) when kv_dtype == I4R.
            qsa_k_scales: carver.carve_scratch_f32(t * n_kv * 4 * scale_mult)?,
            qsa_v_scales: carver.carve_scratch_f32(t * n_kv * 4 * scale_mult)?,
            qsa_rope_cos: carver.carve_scratch_f32(QSA_ROPE_ROWS * 32)?,
            qsa_rope_sin: carver.carve_scratch_f32(QSA_ROPE_ROWS * 32)?,
            qsa_positions: carver.carve_scratch_bytes(t * 4, 256)?,
            qsa_slot_to_page: carver.carve_scratch_bytes(t * 4, 256)?,
            // Wave 18: MoE slot -> token ids, QSA page selection, and the
            // DFlash2 verify / step-advance lane scratch.
            slot_tok_ids: carver.carve_scratch_bytes(t * top_k * 4, 256)?,
            qsa_selected_pages: carver.carve_scratch_bytes(t * 512 * 4, 256)?,
            qsa_num_sel_pages: carver.carve_scratch_bytes(t * 4, 256)?,
            dflash_scratch: carver.carve_scratch_bytes(4096, 256)?,
            // Ferrite v0.3 Tier 2: the LoRA side-branch working set — carved
            // only when LoRA is explicitly enabled (`FERRITE_ENABLE_LORA=1`,
            // `--lora`, or `with_lora = true`), saving +35.09 MiB VRAM when idle.
            // Fold-in-place removes the [T, LORA_MAX_OUT] out_delta buffer and
            // keeps one LORA_MAX_OUT row for online Micro-TTT target/loss scratch.
            lora_side_branch: carver.carve_scratch_bytes(
                if with_lora {
                    LORA_DESC_BYTES
                        + LORA_A_BYTES
                        + LORA_B_BYTES
                        + lora_t * LORA_MAX_IN * 4
                        + LORA_MAX_OUT * 4
                        + 256
                } else {
                    0
                },
                256,
            )?,
        })
    }

    /// Total carved bytes (aligned spans), for budget checks and tests.
    pub fn total_bytes(&self) -> usize {
        [
            &self.hc_stream_4x2048,
            &self.norm_i8,
            &self.norm_scales,
            &self.qkv_bf16,
            &self.gdn_state_ping,
            &self.gdn_state_pong,
            &self.router_ids,
            &self.router_weights,
            &self.moe_mid_i8,
            &self.moe_mid_scales,
            &self.moe_accum_f32,
            &self.dfsrc_taps,
            &self.logits_partial,
            &self.lm_head_logits,
            &self.lm_head_ids,
            &self.grp_exp_ids,
            &self.grp_counts,
            &self.grp_tok_ids,
            &self.grp_out_slots,
            &self.grp_in_slots,
            &self.grp_weights,
            &self.gdn_conv_ring,
            &self.gdn_conv_out,
            &self.gdn_conv_bias,
            &self.qsa_k_pages,
            &self.qsa_v_pages,
            &self.qsa_k_scales,
            &self.qsa_v_scales,
            &self.qsa_rope_cos,
            &self.qsa_rope_sin,
            &self.qsa_positions,
            &self.qsa_slot_to_page,
            &self.slot_tok_ids,
            &self.qsa_selected_pages,
            &self.qsa_num_sel_pages,
            &self.dflash_scratch,
            &self.lora_side_branch,
        ]
        .iter()
        .map(|s| s.byte_offset + s.byte_len)
        .max()
        .unwrap_or(0)
    }

    /// All 37 slices in carve order (overlap / alignment tests).
    pub fn slices(&self) -> [&VramSlice; 37] {
        [
            &self.hc_stream_4x2048,
            &self.norm_i8,
            &self.norm_scales,
            &self.qkv_bf16,
            &self.gdn_state_ping,
            &self.gdn_state_pong,
            &self.router_ids,
            &self.router_weights,
            &self.moe_mid_i8,
            &self.moe_mid_scales,
            &self.moe_accum_f32,
            &self.dfsrc_taps,
            &self.logits_partial,
            &self.lm_head_logits,
            &self.lm_head_ids,
            &self.grp_exp_ids,
            &self.grp_counts,
            &self.grp_tok_ids,
            &self.grp_out_slots,
            &self.grp_in_slots,
            &self.grp_weights,
            &self.gdn_conv_ring,
            &self.gdn_conv_out,
            &self.gdn_conv_bias,
            &self.qsa_k_pages,
            &self.qsa_v_pages,
            &self.qsa_k_scales,
            &self.qsa_v_scales,
            &self.qsa_rope_cos,
            &self.qsa_rope_sin,
            &self.qsa_positions,
            &self.qsa_slot_to_page,
            &self.slot_tok_ids,
            &self.qsa_selected_pages,
            &self.qsa_num_sel_pages,
            &self.dflash_scratch,
            &self.lora_side_branch,
        ]
    }
}

// ---------------------------------------------------------------------------
// ExactScratchLayout (Wave 24B — the exact trunk's planes)
// ---------------------------------------------------------------------------

/// The Wave 24B exact-trunk scratch: the persistent per-layer GDN state /
/// conv history / QSA page pools and the startup-decoded f32 norm planes,
/// plus every transient activation plane the exact tape packs. Carved in
/// the fixed order of the field list by [`ExactScratchLayout::carve_exact`]
/// BEFORE the arena freeze (steady state does 0 `hipMalloc`), and kept
/// separate from [`ActivationScratchLayout`] so the compact carve (and
/// `--full-trunk-smoke`'s <= 64 MiB gate) stays untouched.
///
/// Geometry pins (the live Qwen4-35B-A3B container): 30 GDN layers
/// (`l % 4 != 3`) x `[32, 128, 128]` f32 state + `[3, 8192]` bf16 conv
/// history; 10 QSA layers (`l % 4 == 3`) x 256-page `[2, 4, 256]` i8 KV
/// pools; `ssm_a_log` / `ssm_dt.bias` / `ssm_norm.weight` /
/// `attn_{q,k}_norm.weight` decoded bf16 -> f32 at startup into the
/// per-layer planes the exact recurrent / qknorm kernels read.
///
/// | plane                | type  | size                          |
/// |----------------------|-------|-------------------------------|
/// | `gdn_state_all`      | f32   | `[n_gdn, n_v, 128, 128]`      |
/// | `gdn_conv_state_all` | bf16  | `[n_gdn, 3, conv_ch]`         |
/// | `gdn_conv_bias`      | f32   | `[conv_ch]` (zero plane)      |
/// | `gdn_a_log_f32`      | f32   | `[n_gdn, n_v]`                |
/// | `gdn_dt_bias_f32`    | f32   | `[n_gdn, n_v]`                |
/// | `gdn_ssm_norm_f32`   | f32   | `[n_gdn, 128]`                |
/// | `qsa_q_w_f32`        | f32   | `[n_qsa, head_dim]`           |
/// | `qsa_k_w_f32`        | f32   | `[n_qsa, head_dim]`           |
/// | `qsa_k_pages_all`    | i8    | `[n_qsa, qsa_pages, n_kv, 4, 256]`  |
/// | `qsa_v_pages_all`    | i8    | `[n_qsa, qsa_pages, n_kv, 4, 256]`  |
/// | `qsa_k_scales_all`   | f32   | `[n_qsa, qsa_pages, n_kv, 4]`       |
/// | `qsa_v_scales_all`   | f32   | `[n_qsa, qsa_pages, n_kv, 4]`       |
/// | `qsa_rope_cos/sin`   | f32   | `[QSA_ROPE_ROWS, 32]`         |
/// | `hc_stream`          | bf16  | `[T, hc, hidden]`             |
/// | `hc_norm_bf16`       | bf16  | `[T, hc * hidden]`            |
/// | `hc_z_f32`           | f32   | `[T, 256]`                    |
/// | `hc_inj_f32`         | f32   | `[T, hc]`                     |
/// | `hc_x_bf16`          | bf16  | `[T, hidden]`                 |
/// | `qkv_bf16`           | bf16  | `[T, max(conv_ch + v_dim, 2*n_q*head_dim)]` |
/// | `gdn_conv_out`       | bf16  | `[T, conv_ch]`                |
/// | `gdn_y_bf16`         | bf16  | `[T, v_dim]`                  |
/// | `gdn_ab_f32`         | f32   | `[T, 2 * n_v]`                |
/// | `qsa_k/v_bf16`       | bf16  | `[T, n_kv * head_dim]`        |
/// | `qsa_q_normed_bf16`  | bf16  | `[T, n_q * head_dim]`         |
/// | `norm_i8`            | i8    | `[T, max(2*hidden, v_dim, n_q*head_dim)]` |
/// | `norm_scales`        | f32   | `[T, norm_width / 128]`       |
/// | `router_ids`         | i32   | `[T, top_k]`                  |
/// | `router_weights`     | f32   | `[T, top_k]`                  |
/// | `slot_tok_ids`       | u32   | `[T * top_k]`                 |
/// | `qsa_positions`      | u32   | `[T]`                         |
/// | `qsa_slot_to_page`   | u32   | `[T]`                         |
/// | `qsa_selected_pages` | i32   | `[T, 512]`                    |
/// | `qsa_num_sel_pages`  | u32   | `[T]`                         |
/// | `moe_mid_i8`         | i8    | `[T * (top_k + 1), 512]`      |
/// | `moe_mid_scales`     | f32   | `[T * (top_k + 1), 4]`        |
/// | `moe_slot_f32`       | f32   | `[T * top_k, hidden]`       |
/// | `shexp_gate_f32`     | f32   | `[T]`                         |
/// | `shexp_down_f32`     | f32   | `[T, hidden]`                 |
/// | `lm_head_logits`     | f32   | `[T, n_chunks]`               |
/// | `lm_head_ids`        | i32   | `[T, n_chunks]`               |
/// | `ple_e_bf16`         | bf16  | `[T, 2048]` (Wave 27A)        |
/// | `ple_e_i8`           | i8    | `[T, 2048]` (Wave 27A)        |
/// | `ple_e_scales`       | f32   | `[T, 16]` (Wave 27A)          |
/// | `ple_k_bf16`         | bf16  | `[T, 8192]` (Wave 27A)        |
/// | `ple_v_bf16`         | bf16  | `[T, 2048]` (Wave 27A)        |
/// | `ple_gv_bf16`        | bf16  | `[T, 8192]` (Wave 27A)        |
/// | `ple_gvn_bf16`       | bf16  | `[T, 8192]` (Wave 27A)        |
/// | `ple_conv_hist_bf16` | bf16  | `[9, 8192]` zero-filled (W27A)|
#[derive(Clone, Debug)]
pub struct ExactScratchLayout {
    // -- persistent state (zero-filled / uploaded at startup) --
    /// `[n_gdn, n_v, 128, 128]` f32 per-GDN-layer recurrent state
    /// (slice `gdn_idx = l - l / 4`).
    pub gdn_state_all: VramSlice,
    /// `[n_gdn, 3, conv_ch]` bf16 per-layer conv rollback history (in/out).
    pub gdn_conv_state_all: VramSlice,
    /// `[conv_ch]` f32 zero-filled conv bias (shared; Wave 19 precedent).
    pub gdn_conv_bias: VramSlice,
    /// `[n_gdn, n_v]` f32 `ssm_a_log` decoded from the `.rad` bf16 plane.
    pub gdn_a_log_f32: VramSlice,
    /// `[n_gdn, n_v]` f32 `ssm_dt.bias` decoded from the `.rad` bf16 plane.
    pub gdn_dt_bias_f32: VramSlice,
    /// `[n_gdn, 128]` f32 `ssm_norm.weight` decoded from the `.rad` bf16 plane.
    pub gdn_ssm_norm_f32: VramSlice,
    /// `[n_qsa, head_dim]` f32 `attn_q_norm.weight` decoded at startup.
    pub qsa_q_w_f32: VramSlice,
    /// `[n_qsa, head_dim]` f32 `attn_k_norm.weight` decoded at startup.
    pub qsa_k_w_f32: VramSlice,
    /// `[n_qsa, qsa_pages, n_kv, 4, head_dim]` i8 per-QSA-layer K page
    /// pool (Wave 78A: `qsa_pages` = the carved capacity, 256 by default,
    /// up to 163,840 at 640K context).
    pub qsa_k_pages_all: VramSlice,
    /// `[n_qsa, qsa_pages, n_kv, 4, head_dim]` i8 per-QSA-layer V page
    /// pool.
    pub qsa_v_pages_all: VramSlice,
    /// `[n_qsa, qsa_pages, n_kv, 4]` f32 K per-slot scales.
    pub qsa_k_scales_all: VramSlice,
    /// `[n_qsa, qsa_pages, n_kv, 4]` f32 V per-slot scales.
    pub qsa_v_scales_all: VramSlice,
    /// `[QSA_ROPE_ROWS, 32]` f32 RoPE cos table (theta from the config).
    /// Wave 78A: positions below `QSA_ROPE_ROWS` read this table (bit-exact);
    /// positions above it compute the same formula on the fly in the kernel.
    pub qsa_rope_cos: VramSlice,
    /// `[QSA_ROPE_ROWS, 32]` f32 RoPE sin table.
    pub qsa_rope_sin: VramSlice,
    // -- transient activations --
    /// `[T, hc, hidden]` bf16 residual stream (HC read input).
    pub hc_stream: VramSlice,
    /// `[T, hc * hidden]` bf16 grouped-RMSNorm output.
    pub hc_norm_bf16: VramSlice,
    /// `[T, 256]` f32 HC low-rank z plane.
    pub hc_z_f32: VramSlice,
    /// `[T, hc]` f32 per-token HC write gains.
    pub hc_inj_f32: VramSlice,
    /// `[T, hidden]` bf16 HC-read block input x.
    pub hc_x_bf16: VramSlice,
    /// `[T, qkv_width]` bf16 projection output (GDN q|k|v|z / QSA q|gate).
    pub qkv_bf16: VramSlice,
    /// `[T, conv_ch]` bf16 SiLU(conv) output.
    pub gdn_conv_out: VramSlice,
    /// `[T, v_dim]` bf16 recurrent output rows.
    pub gdn_y_bf16: VramSlice,
    /// `[T, 2 * n_v]` f32 GDN a/b gate inputs.
    pub gdn_ab_f32: VramSlice,
    /// Wave 81 Phase 3: `[T, n_v, 64]` bf16 chunked-WY lower-triangular inverse `A`.
    pub gdn_wy_a_bf16: VramSlice,
    /// Wave 81 Phase 3: `[T, n_v]` f32 per-chunk cumsum gate `g_cs <= 0`.
    pub gdn_wy_g_f32: VramSlice,
    /// Wave 81 Phase 3: `[T, n_v]` f32 `beta = sigmoid(b)`.
    pub gdn_wy_beta_f32: VramSlice,
    /// `[T, n_kv * head_dim]` bf16 QSA K projection output.
    pub qsa_k_bf16: VramSlice,
    /// `[T, n_kv * head_dim]` bf16 QSA V projection output.
    pub qsa_v_bf16: VramSlice,
    /// `[T, n_q * head_dim]` bf16 normed + rotated Q queries.
    pub qsa_q_normed_bf16: VramSlice,
    /// `[T, norm_width]` i8 shared rotated-int8 activation plane.
    pub norm_i8: VramSlice,
    /// `[T, norm_width / 128]` f32 shared per-128-K scales.
    pub norm_scales: VramSlice,
    /// `[T, top_k]` i32 routed expert ids.
    pub router_ids: VramSlice,
    /// `[T, top_k]` f32 routed expert weights.
    pub router_weights: VramSlice,
    /// `[T * top_k]` u32 MoE slot -> token id plane.
    pub slot_tok_ids: VramSlice,
    /// `[T]` u32 per-token context positions.
    pub qsa_positions: VramSlice,
    /// `[T]` u32 paged slot -> page id map.
    pub qsa_slot_to_page: VramSlice,
    /// `[T, 512]` i32 QSA selected-page ids (contiguous prefix).
    pub qsa_selected_pages: VramSlice,
    /// `[T]` u32 QSA selected-page counts.
    pub qsa_num_sel_pages: VramSlice,
    /// `[T * (top_k + 1), 512]` i8 MoE mid activations (shared slot last).
    pub moe_mid_i8: VramSlice,
    /// `[T * (top_k + 1), 4]` f32 MoE mid scales.
    pub moe_mid_scales: VramSlice,
    /// `[T * top_k, 512]` f32 MoE mid plane (Wave 50A: the wide-grid
    /// decoupled gate_up's SiLU(gate)*up output at T = 8; the
    /// `ferrite_moe_mid_fwht128_quant_i8` epilogue consumes it into
    /// `moe_mid_i8` / `moe_mid_scales`). F32 form = bit-exact vs the
    /// fused 8w's s_v plane. No shared-expert slot — the shared expert
    /// writes `moe_mid_i8` directly.
    pub moe_mid_bf16: VramSlice,
    /// `[T * top_k, hidden]` f32 MoE down per-slot plane (Wave 32B: the
    /// zero-atomic down kernels store one weighted row per routed slot,
    /// slot id = tok * top_k + k; the `_slots` HC writers fold
    /// k = 0..top_k-1 in strict ascending order — no zeroing launch).
    pub moe_slot_f32: VramSlice,
    /// `[T]` f32 shared-expert sigmoid gate scalars.
    pub shexp_gate_f32: VramSlice,
    /// `[T, hidden]` f32 shared-expert down output.
    pub shexp_down_f32: VramSlice,
    /// `[T, n_chunks]` f32 LM head stage-2 partial max logits.
    pub lm_head_logits: VramSlice,
    /// `[T, n_chunks]` i32 LM head stage-2 partial argmax ids.
    pub lm_head_ids: VramSlice,
    /// Wave 75B: `[vocab, hidden / 2]` u8 hi nibble plane (H = u >> 4,
    /// 4 bits per weight) immediately followed by `[vocab, hidden / 2]`
    /// u8 lo nibble plane (L = u & 15, 4 bits per weight) — the load-time
    /// `ferrite_repack_i8_to_bitplanes` output over the ORIGINAL output.weight
    /// i8 plane (which stays resident for the exact pass). Wave 76A: the
    /// 4+4 nibble option-B layout (byte j = code j in its low nibble,
    /// code j+4 in its high nibble); the screen reads ONLY the hi plane.
    pub lm_head_i8p_bitplanes: VramSlice,
    /// Wave 75B: `[T, vocab]` f32 stage-1 upper bounds (one per token row;
    /// `ferrite_lm_head_i8p_screen` writes, `ferrite_lm_head_i8p_exact` reads).
    pub lm_head_i8p_upper: VramSlice,
    /// Wave 76A: `[T, ceil(vocab / 32)]` f32 per-(token, chunk) max upper
    /// (the screen's 248 KiB chunk summary; the exact kernel skips a dead
    /// chunk with one scalar load per token instead of touching 32 rows).
    pub lm_head_i8p_chunk_upper: VramSlice,
    /// Wave 75B: `[T]` u32 per-token mapped max-lower state (the screen's
    /// atomicMax target; the exact kernel's last reader per token resets
    /// it to the zero-filled startup value for the next step).
    pub lm_head_i8p_state: VramSlice,
    /// Wave 75B: `[T]` u32 per-token reader counters — the exact kernel's
    /// last reader per token resets it (and the state word) for the next
    /// step; the zero-filled startup value is the reset value.
    pub lm_head_i8p_done: VramSlice,
    // -- Wave 27A: the GPU Layer-1 PLE seam planes (< 4 MiB total at
    //    max_batch = 64; `ple_conv_hist_bf16` is zero-filled at startup). --
    /// `[T, 2048]` bf16 gathered n-gram embedding rows (the CPU
    /// `PleNgramGatherer::gather_tokens_bf16` H2D target).
    pub ple_e_bf16: VramSlice,
    /// `[T, 2048]` i8 FWHT-rotated quantized `ple_e` rows.
    pub ple_e_i8: VramSlice,
    /// `[T, 16]` f32 per-128 symmetric quantize scales of `ple_e_i8`.
    pub ple_e_scales: VramSlice,
    /// `[T, 8192]` bf16 `ple_key @ e` key projection output.
    pub ple_k_bf16: VramSlice,
    /// `[T, 2048]` bf16 `ple_value @ e` value projection output.
    pub ple_v_bf16: VramSlice,
    /// `[T, 8192]` bf16 gate output `gv = g * v`.
    pub ple_gv_bf16: VramSlice,
    /// `[T, 8192]` bf16 `gvn = RMSNorm(gv) * (1 + norm_conv)`.
    pub ple_gvn_bf16: VramSlice,
    /// `[9, 8192]` bf16 persistent dilated conv history (in-place rolled
    /// by `ferrite_ple_conv_inject_bf16`; cold = zeros at startup). With
    /// `n_seqs > 1` the plane holds `[n_seqs, 9, 8192]` (one history per
    /// lockstep sequence).
    pub ple_conv_hist_bf16: VramSlice,
    // -- Wave 32A: DFlash2 tap capture for speculative decoding. --
    /// `[T, dflash2_layers.max(1) * hidden]` bf16 DFlash2 tap concat
    /// (rows = tokens, columns = taps [19,23,27,31,35] ascending — exactly
    /// the `Dflash2Runner::ingest_context_taps` input layout). Written by
    /// the spec tape's `ferrite_dflash2_tap_gather` steps; unused by the plain
    /// exact tape (always carved: 160 KiB at T = 8).
    pub dfsrc_taps: VramSlice,
    // -- Wave 29A: the grouped-M16 MoE descriptor slices (the on-GPU
    //    builder `ferrite_moe_build_groups_m16` writes them every T >= 2
    //    step; `max_groups = max_batch * top_k` slots). --
    /// `[max_groups]` u32 expert id (0..255) per group.
    pub grp_exp_ids: VramSlice,
    /// `[max_groups]` u32 valid slots (1..16; trailing groups 0).
    pub grp_counts: VramSlice,
    /// `[max_groups, 16]` u32 token index per slot.
    pub grp_tok_ids: VramSlice,
    /// `[max_groups, 16]` u32 destination mid slot id (t * top_k + s).
    pub grp_out_slots: VramSlice,
    /// `[max_groups, 16]` f32 router weight per slot.
    pub grp_weights: VramSlice,
    /// Wave 48A: the fused router+builder's global arrive/depart barrier
    /// (`[2]` u32 = 8 B). Zero-filled once at startup; the kernel's last
    /// leaver resets BOTH words before exiting, so the plane is clean for
    /// every later launch and hipGraph replays work across unlimited steps.
    pub moe_barrier: VramSlice,
    /// Wave 56A leg H: the fused HC read's arrive/depart barrier
    /// (`[2 * ceil(T/16)]` u32, one pair per 16-token tile; 32 B carves
    /// the T <= 32 range). Zero-filled once at startup; the A half's
    /// arrive counter is the gate the B half spins on, and the last B
    /// leaver resets both words, so hipGraph replays work across steps.
    pub hc_barrier: VramSlice,
    /// Wave 75D: persistent single-launch MoE combined output (`[T, hidden]`
    /// f32, strict ascending `k = 0..top_k-1` reduction written by `ferrite_pk_moe_u4_t8`).
    pub moe_combined_f32: VramSlice,
    /// Wave 75D: persistent single-launch MoE barrier array (`1024 B` =
    /// `[pk_done, done[max_groups], span_done[hidden/128]]` u32s). Zero-filled
    /// at startup and self-reset by the last CTA on exit for hipGraph replay.
    pub pk_moe_barrier: VramSlice,
    /// Wave 80: QSA block-indexer permanent block keys (`[n_qsa * ns * pages, 128]` bf16).
    pub qsa_idx_blk_k_all: VramSlice,
    /// Wave 80: QSA block-indexer 16-slot raw-K ring (`[n_qsa * ns * 16, 128]` bf16;
    /// rollback-safe for any spec verify width T <= 13).
    pub qsa_idx_tail_k_all: VramSlice,
    /// Wave 80: QSA block-indexer QK projection scratch (`[T, 640]` bf16).
    pub qsa_idx_qk_bf16: VramSlice,
    /// Wave 80: QSA block-indexer normed+rotated query heads (`[T, 512]` bf16).
    pub qsa_idx_q_bf16: VramSlice,
    /// Wave 80/81/82/92: QSA block-indexer per-page ReLU scores
    /// (`max(min(T, 64) * pages * 4, 40 MiB)` when `T > 64 && qsa_pages >= 4096`).
    /// Wave 92: `usel` (`G=16, T=2048, W=512, upitch=8224`, 6.32 MiB) aliases
    /// this plane AFTER `select_top512` finishes, with zero extra VRAM.
    pub qsa_idx_scores_f32: VramSlice,
    /// Wave 83: one-shot decoded TrellisU5 `[max(qkv_width, qsa_qg_width), hidden]` i8
    /// plane (24 MiB when `T >= 256`; 256 B dummy when `T < 256`).
    pub trellis_u5_decode_i8: VramSlice,
    /// Wave 83/92: split-block QSA top-512 selection scratch (`2 MiB` when
    /// `qsa_pages > 16384`, else `524,800` B):
    /// Wave 83 `T <= 16, C = 8` uses +0 [256 KiB], +262144 [256 KiB], +524288 [512 B];
    /// Wave 92 `T <= 16, C <= 32` needs `chunk_ids` 1 MiB + `chunk_scores` 1 MiB +
    /// `chunk_counts` 2 KiB = 2,099,200 B). Strictly separate from
    /// `qsa_idx_scores_f32` (chunk select reads scores) so zero aliasing occurs.
    pub qsa_sel_scratch: VramSlice,
    /// Wave 83: split-KV QSA pair attention scratch for `T <= 16, n_splits = 8`
    /// (`o_part` +0 [2 MiB], `m_part` +2097152 [8 KiB], `l_part` +2105344 [8 KiB]).
    pub qsa_splitkv_scratch: VramSlice,
    /// Wave 84: pre-decoded HC PF2 `w_down` fragment-order bf16 (`[lr, hc * hidden]`
    /// = 4 MiB when `T >= 256`; 256 B dummy when `T < 256`).
    pub hc_pf2_w_down_bf16: VramSlice,
    /// Wave 84: pre-decoded HC PF3 `w_up` row-major bf16 (`[hc * hidden, lr]`
    /// = 4 MiB when `T >= 256`; 256 B dummy when `T < 256`).
    pub hc_pf2_w_up_bf16: VramSlice,
    /// Wave 85: K-split FP32 partials for `ferrite_w85_hc_down_inj_pf2_bal`
    /// (`[4, T, EXACT_HC_LOW_RANK + 4]` f32 when `T >= 256`; 256 B dummy when `T < 256`).
    pub hc_pf2_part_f32: VramSlice,
    /// Wave 87: per-token RMSNorm rsqrt scales (`[T, hc]` f32 when `T >= 512`;
    /// 256 B dummy when `T < 512`) for OutNorm-eliminated HC writers & readers.
    pub hc_norm_scales_f32: VramSlice,
    /// Wave 87: on-GPU stage-2 greedy LM-head argmax logits (`[T]` f32).
    pub lm_head_argmax_logits: VramSlice,
    /// Wave 87: on-GPU stage-2 greedy LM-head argmax token ids (`[T]` i32).
    pub lm_head_argmax_ids: VramSlice,
    /// Wave 88: pre-folded HC PF2 `w_inj` (`[4, hc * hidden]` bf16 = 64 KiB
    /// when `T >= 512`; 256 B dummy when `T < 512`).
    pub hc_pf2_w_inj_bf16: VramSlice,
    /// Wave 88 / v0.2: on-GPU stage-2 top-64 LM-head logits (`[min(T, 32), 64]` f32 = 8 KiB at `T >= 32`).
    pub lm_head_topk_logits: VramSlice,
    /// Wave 88 / v0.2: on-GPU stage-2 top-64 LM-head token ids (`[min(T, 32), 64]` i32 = 8 KiB at `T >= 32`).
    pub lm_head_topk_ids: VramSlice,
    /// Wave 97 / v0.2: device-resident logical-to-physical QSA KV page table
    /// (`[n_seqs, qsa_pool_pages]` u32) when [`Self::shared_qsa_pool`] is `true`;
    /// empty (`byte_offset: 0, byte_len: 0`) in legacy per-sequence carves and
    /// skipped by [`Self::slices`] when `byte_len == 0`.
    pub qsa_page_table_dev: VramSlice,
    /// Wave 97 / v0.2: `true` when QSA KV pages / scales / block-indexer keys
    /// are carved as one shared physical pool (`ns_qsa = 1`) indexed through
    /// [`Self::qsa_page_table_dev`]; `false` for legacy per-sequence carves.
    pub shared_qsa_pool: bool,
    /// Wave 97 / v0.2: total physical QSA KV pages carved in the pool.
    pub qsa_pool_pages: usize,
    /// Wave 29A: the independent lockstep sequences of batched decode
    /// mode (1 = the chain/prefill carve; the state planes above repeat
    /// per sequence). Plain metadata — not a carved slice.
    pub n_seqs: usize,
    /// Wave 78A: the QSA page-pool capacity carved into this layout
    /// (`qsa_pages_for_max_context`, default 256 pages = 1,024 tokens,
    /// up to 163,840 pages = 655,360 tokens via `FERRITE_MAX_CONTEXT`). The
    /// packer's per-layer page/scale strides and the per-step page
    /// staging MUST read this field, never [`EXACT_QSA_MAX_PAGES`].
    /// Plain metadata — not a carved slice.
    pub qsa_pages: usize,
}

/// Wave 92: page-capacity threshold above which `qsa_idx_scores_f32` enforces a
/// 40 MiB floor (`180K` `win_max` rises from 64 to 224+, while `640K` is already
/// ~40 MiB so zero extra VRAM is added at 640K).
pub const QSA_IDX_SCORES_FLOOR_PAGES: usize = 4096;
/// Wave 92: 40 MiB minimum byte floor for `qsa_idx_scores_f32` when
/// `qsa_pages >= 4096` (also covers the 6.32 MiB `usel` alias after selection).
pub const QSA_IDX_SCORES_MIN_BYTES: usize = 40 * 1024 * 1024;
/// Whether screened nibble-plane LM-head scratch (`lm_head_i8p_*`, ~493 MiB)
/// should be carved in paged serve mode. Default `false` (screened LM head is
/// opt-in via `FERRITE_LM_HEAD_SCREENED=1` or `FERRITE_GREEDY_SCREENED=1`).
pub fn lm_head_screened_from_env() -> bool {
    std::env::var("FERRITE_LM_HEAD_SCREENED").is_ok_and(|v| v == "1")
        || std::env::var("FERRITE_GREEDY_SCREENED").is_ok_and(|v| v == "1")
}

/// Wave 92: `qsa_sel_scratch` size for `C <= 32, T <= 16` chunk select
/// (`chunk_ids` 1 MiB + `chunk_scores` 1 MiB + `chunk_counts` 2 KiB = 2,099,200 B).
pub const QSA_SEL_SCRATCH_MIN_BYTES: usize = 2 * 1024 * 1024 + 2048;

impl ExactScratchLayout {
    /// Carve every exact-trunk plane from `carver` in the fixed order of
    /// the field list. Call before [`VramArena::freeze`]; the backend
    /// zero-fills the persistent span and uploads the decoded f32 norm
    /// planes + RoPE tables at startup. Single-sequence (chain) carve:
    /// [`carve_exact_batched`](Self::carve_exact_batched) with
    /// `n_seqs = 1`.
    pub fn carve_exact<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_t: usize,
    ) -> Result<Self, HalError> {
        Self::carve_exact_batched(carver, cfg, max_t, 1, EXACT_QSA_MAX_PAGES)
    }

    /// Wave 29A — the batched-decode carve: identical to
    /// [`carve_exact`](Self::carve_exact) except the PERSISTENT state
    /// planes repeat per lockstep sequence (`n_seqs`): the GDN recurrent
    /// state (`[n_gdn, n_seqs, n_v, 128, 128]` f32), the GDN conv
    /// rollback histories, the QSA K/V page pools + per-slot scales
    /// (`[n_qsa, n_seqs, pages, ...]`), and the GPU PLE conv histories
    /// (`[n_seqs, 9, 8192]` bf16). The transient activation planes stay
    /// single-copy at `max_t` rows (batched decode runs ONE batched
    /// `T = n_seqs` launch per heavy phase; the per-seq phases index the
    /// same rows by sequence). The grouped-M16 MoE descriptor slices
    /// (`grp_*`, `max_groups = max_batch * top_k`) are always carved.
    /// `n_seqs = 1` reproduces the chain carve exactly (zero overhead).
    #[allow(clippy::too_many_arguments)]
    pub fn carve_exact_batched<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_batch: usize,
        n_seqs: usize,
        qsa_max_pages: usize,
    ) -> Result<Self, HalError> {
        Self::carve_exact_impl(
            carver,
            cfg,
            max_batch,
            n_seqs,
            qsa_max_pages,
            false,
            ferrite_kv::KvDtype::from_env(),
            true,
        )
    }

    /// Explicit `kv_dtype` variant of [`Self::carve_exact_batched`], allowing
    /// tests and callers to select `KvDtype::I4R` without mutating process env.
    #[allow(clippy::too_many_arguments)]
    pub fn carve_exact_batched_with_kv_dtype<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_batch: usize,
        n_seqs: usize,
        qsa_max_pages: usize,
        kv_dtype: ferrite_kv::KvDtype,
    ) -> Result<Self, HalError> {
        Self::carve_exact_impl(
            carver,
            cfg,
            max_batch,
            n_seqs,
            qsa_max_pages,
            false,
            kv_dtype,
            true,
        )
    }

    /// Wave 97 / v0.2 — live continuous-batching carve (`C = 1..=4`) with one
    /// SHARED dynamic physical QSA KV pool across all resident sequences:
    /// - per-sequence recurrent / conv / PLE / indexer-tail planes repeat
    ///   `ns = n_seqs.max(1)` times (`gdn_state_all`, `gdn_conv_state_all`,
    ///   `ple_conv_hist_bf16`, `qsa_idx_tail_k_all`);
    /// - QSA K/V pages, K/V scales, and block-indexer keys carve a single
    ///   shared physical pool (`ns_qsa = 1`, `pool_pages` pages total);
    /// - `qsa_page_table_dev` (`[ns, pool_pages]` u32) maps `(slot, logical_page)`
    ///   to physical pool page IDs on device.
    ///
    /// Paged continuous-batching QSA KV requires `KvDtype::I8` (1 f32/slot scales).
    #[allow(clippy::too_many_arguments)]
    pub fn carve_exact_shared_paged<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_batch: usize,
        n_seqs: usize,
        pool_pages: usize,
    ) -> Result<Self, HalError> {
        Self::carve_exact_impl(
            carver,
            cfg,
            max_batch,
            n_seqs,
            pool_pages,
            true,
            ferrite_kv::KvDtype::I8,
            lm_head_screened_from_env(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn carve_exact_impl<C: ScratchCarver + ?Sized>(
        carver: &mut C,
        cfg: &Qwen4ModelConfig,
        max_batch: usize,
        n_seqs: usize,
        qsa_max_pages: usize,
        shared_qsa_pool: bool,
        kv_dtype: ferrite_kv::KvDtype,
        with_lm_head_screened: bool,
    ) -> Result<Self, HalError> {
        let scale_mult = if kv_dtype == ferrite_kv::KvDtype::I4R {
            2
        } else {
            1
        };
        let t = max_batch.max(1);
        let ns = n_seqs.max(1);
        let ns_qsa = if shared_qsa_pool { 1 } else { ns };
        let hidden = cfg.hidden_size;
        let hc = cfg.hc_count;
        let top_k = cfg.experts_top_k;
        let n_q = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let head_dim = cfg.head_dim;
        // Wave 20 floor: the exact recurrent kernel launches
        // max(n_v_heads, 32) V heads; the state planes follow.
        let n_v = cfg.n_v_heads.max(GDN_STATE_MIN_HEADS);
        let n_k = cfg.n_k_heads;
        let k_dim = n_k * EXACT_GDN_HEAD_DIM;
        let v_dim = n_v * EXACT_GDN_HEAD_DIM;
        let conv_ch = 2 * k_dim + v_dim;
        let gdn_qkv_width = conv_ch + v_dim;
        let qsa_qg_width = 2 * n_q * head_dim;
        let qkv_width = gdn_qkv_width.max(qsa_qg_width);
        let n_qsa = (0..cfg.n_layers).filter(|l| l % 4 == 3).count();
        let n_gdn = cfg.n_layers - n_qsa;
        let norm_width = (2 * hidden).max(v_dim).max(n_q * head_dim);
        let n_chunks = cfg.vocab_size.div_ceil(32);
        let pages = qsa_max_pages;
        // Wave 29A: the grouped-M16 descriptor budget (builder max_groups
        // = max_batch * top_k; 16 slots per group).
        let max_groups = t * top_k;

        Ok(Self {
            gdn_state_all: carver.carve_scratch_f32(n_gdn * ns * n_v * 128 * 128)?,
            gdn_conv_state_all: carver.carve_scratch_bytes(n_gdn * ns * 3 * conv_ch * 2, 256)?,
            gdn_conv_bias: carver.carve_scratch_f32(conv_ch)?,
            gdn_a_log_f32: carver.carve_scratch_f32(n_gdn * n_v)?,
            gdn_dt_bias_f32: carver.carve_scratch_f32(n_gdn * n_v)?,
            gdn_ssm_norm_f32: carver.carve_scratch_f32(n_gdn * EXACT_GDN_HEAD_DIM)?,
            qsa_q_w_f32: carver.carve_scratch_f32(n_qsa * head_dim)?,
            qsa_k_w_f32: carver.carve_scratch_f32(n_qsa * head_dim)?,
            qsa_k_pages_all: carver.carve_scratch_bytes(n_qsa * ns_qsa * pages * n_kv * EXACT_QSA_PAGE_SLOTS * head_dim, 256)?,
            qsa_v_pages_all: carver.carve_scratch_bytes(n_qsa * ns_qsa * pages * n_kv * EXACT_QSA_PAGE_SLOTS * head_dim, 256)?,
            // Only double QSA scale slots (2 f32/slot) when kv_dtype == I4R;
            // i8 mode carves 1 f32/slot, reclaiming +100.0 MiB at 640K.
            qsa_k_scales_all: carver.carve_scratch_f32(n_qsa * ns_qsa * pages * n_kv * EXACT_QSA_PAGE_SLOTS * scale_mult)?,
            qsa_v_scales_all: carver.carve_scratch_f32(n_qsa * ns_qsa * pages * n_kv * EXACT_QSA_PAGE_SLOTS * scale_mult)?,
            qsa_rope_cos: carver.carve_scratch_f32(QSA_ROPE_ROWS * 32)?,
            qsa_rope_sin: carver.carve_scratch_f32(QSA_ROPE_ROWS * 32)?,
            hc_stream: carver.carve_scratch_bytes(t * hc * hidden * 2, 256)?,
            hc_norm_bf16: carver.carve_scratch_bytes(t * hc * hidden * 2, 256)?,
            hc_z_f32: carver.carve_scratch_f32(t * EXACT_HC_LOW_RANK)?,
            hc_inj_f32: carver.carve_scratch_f32(t * hc)?,
            hc_x_bf16: carver.carve_scratch_bytes(t * hidden * 2, 256)?,
            qkv_bf16: carver.carve_scratch_bytes(t * qkv_width * 2, 256)?,
            gdn_conv_out: carver.carve_scratch_bytes(t * conv_ch * 2, 256)?,
            gdn_y_bf16: carver.carve_scratch_bytes(t * v_dim * 2, 256)?,
            gdn_ab_f32: carver.carve_scratch_f32(t * 2 * n_v)?,
            gdn_wy_a_bf16: carver.carve_scratch_bytes(t * n_v * 64 * 2, 256)?,
            gdn_wy_g_f32: carver.carve_scratch_f32(t * n_v)?,
            gdn_wy_beta_f32: carver.carve_scratch_f32(t * n_v)?,
            qsa_k_bf16: carver.carve_scratch_bytes(t * n_kv * head_dim * 2, 256)?,
            qsa_v_bf16: carver.carve_scratch_bytes(t * n_kv * head_dim * 2, 256)?,
            qsa_q_normed_bf16: carver.carve_scratch_bytes(t * n_q * head_dim * 2, 256)?,
            norm_i8: carver.carve_scratch_bytes(t * norm_width, 256)?,
            norm_scales: carver.carve_scratch_f32(t * (norm_width / 128))?,
            router_ids: carver.carve_scratch_bytes(t * top_k * 4, 256)?,
            router_weights: carver.carve_scratch_f32(t * top_k)?,
            slot_tok_ids: carver.carve_scratch_bytes(t * top_k * 4, 256)?,
            qsa_positions: carver.carve_scratch_bytes(t * 4, 256)?,
            qsa_slot_to_page: carver.carve_scratch_bytes(t * 4, 256)?,
            qsa_selected_pages: carver.carve_scratch_bytes(t * EXACT_QSA_SELECTED_STRIDE * 4, 256)?,
            qsa_num_sel_pages: carver.carve_scratch_bytes(t * 4, 256)?,
            moe_mid_i8: carver.carve_scratch_bytes(t * (top_k + 1) * MOE_INTER_DIM, 256)?,
            moe_mid_scales: carver.carve_scratch_f32(t * (top_k + 1) * (MOE_INTER_DIM / 128))?,
            // Wave 50A: the wide-grid decoupled gate_up's mid plane
            // (T * top_k routed slots; no shared-expert slot). F32 form
            // (FERRITE_W50_MID_F32): bit-exact vs the fused 8w's s_v plane;
            // the bf16 probe variant would be half the bytes.
            moe_mid_bf16: carver.carve_scratch_bytes(t * top_k * MOE_INTER_DIM * 4, 256)?,
            // Wave 32B: the deterministic zero-atomic MoE down output — one
            // f32 row per routed slot ([t * top_k, hidden]; the slot ids are
            // tok * top_k + k). Replaces the atomicAdd-ed [t, hidden]
            // accumulator: the _slots HC writers fold k = 0..top_k-1 in
            // ascending order, so no zeroing launch is needed.
            moe_slot_f32: carver.carve_scratch_f32(t * top_k * hidden)?,
            shexp_gate_f32: carver.carve_scratch_f32(t)?,
            shexp_down_f32: carver.carve_scratch_f32(t * hidden)?,
            // Paged serve only runs LM head on <= 32 spec-verify rows or 1 prefill tail row.
            lm_head_logits: carver.carve_scratch_f32(
                if shared_qsa_pool { t.min(64) } else { t } * n_chunks,
            )?,
            lm_head_ids: carver.carve_scratch_bytes(
                if shared_qsa_pool { t.min(64) } else { t } * n_chunks * 4,
                256,
            )?,
            // Wave 75B: screened nibble-plane LM head (~493 MiB) is only carved
            // when `with_lm_head_screened` is enabled (opt-in in paged serve),
            // leaving 256-byte aligned non-empty sentinels when disabled.
            lm_head_i8p_bitplanes: carver.carve_scratch_bytes(
                if with_lm_head_screened {
                    cfg.vocab_size as usize * cfg.hidden_size
                } else {
                    256
                },
                256,
            )?,
            lm_head_i8p_upper: carver.carve_scratch_f32(if with_lm_head_screened {
                t.min(8) * cfg.vocab_size as usize
            } else {
                64
            })?,
            lm_head_i8p_chunk_upper: carver.carve_scratch_f32(if with_lm_head_screened {
                t.min(8) * (cfg.vocab_size as usize).div_ceil(32)
            } else {
                64
            })?,
            lm_head_i8p_state: carver.carve_scratch_bytes(t.min(8) * 4, 256)?,
            lm_head_i8p_done: carver.carve_scratch_bytes(t.min(8) * 4, 256)?,
            ple_e_bf16: carver.carve_scratch_bytes(t * PLE_EMBED_DIM * 2, 256)?,
            ple_e_i8: carver.carve_scratch_bytes(t * PLE_EMBED_DIM, 256)?,
            ple_e_scales: carver.carve_scratch_f32(t * (PLE_EMBED_DIM / 128))?,
            ple_k_bf16: carver.carve_scratch_bytes(t * PLE_HN * 2, 256)?,
            ple_v_bf16: carver.carve_scratch_bytes(t * PLE_N_EMBD * 2, 256)?,
            ple_gv_bf16: carver.carve_scratch_bytes(t * PLE_HN * 2, 256)?,
            ple_gvn_bf16: carver.carve_scratch_bytes(t * PLE_HN * 2, 256)?,
            ple_conv_hist_bf16: carver.carve_scratch_bytes(ns * PLE_HIST * PLE_HN * 2, 256)?,
            dfsrc_taps: carver.carve_scratch_bytes(t * cfg.dflash2_layers.max(1) * hidden * 2, 256)?,
            grp_exp_ids: carver.carve_scratch_bytes(max_groups * 4, 256)?,
            grp_counts: carver.carve_scratch_bytes(max_groups * 4, 256)?,
            grp_tok_ids: carver.carve_scratch_bytes(max_groups * 16 * 4, 256)?,
            grp_out_slots: carver.carve_scratch_bytes(max_groups * 16 * 4, 256)?,
            grp_weights: carver.carve_scratch_bytes(max_groups * 16 * 4, 256)?,
            // Wave 48A: the fused router+builder barrier (arrive + depart
            // u32 words). The startup zero-fill wipes it; the kernel's
            // last leaver resets both words after every launch.
            moe_barrier: carver.carve_scratch_bytes(8, 8)?,
            // Wave 56A / 81: the fused HC read's arrive/depart barrier (two
            // u32 words per 16-token tile, floor 32 B for T <= 64).
            hc_barrier: carver.carve_scratch_bytes(t.div_ceil(16).max(4) * 8, 8)?,
            moe_combined_f32: carver.carve_scratch_f32(t * hidden)?,
            pk_moe_barrier: carver.carve_scratch_bytes(1024, 256)?,
            qsa_idx_blk_k_all: carver.carve_scratch_bytes(n_qsa * ns_qsa * pages * 128 * 2, 256)?,
            qsa_idx_tail_k_all: carver.carve_scratch_bytes(n_qsa * ns * 16 * 128 * 2, 256)?,
            qsa_idx_qk_bf16: carver.carve_scratch_bytes(t * 640 * 2, 256)?,
            qsa_idx_q_bf16: carver.carve_scratch_bytes(t * 512 * 2, 256)?,
            // Wave 81 / 82 / 92: score + select runs in dynamic packed windows.
            // Floor at 40 MiB only when `t > 64 && pages >= 4096` (for `t <= 64`,
            // all `t` tokens fit in 1 window, so flooring wastes VRAM on small-T
            // fixtures). At `t > 64`, 180K ctx (`win_max` 64 -> 224+) matches
            // 640K's ~40 MiB budget with zero extra VRAM at 640K.
            qsa_idx_scores_f32: carver.carve_scratch_f32({
                let base = t.min(64) * pages;
                if t > 64 && pages >= QSA_IDX_SCORES_FLOOR_PAGES {
                    base.max(QSA_IDX_SCORES_MIN_BYTES / 4)
                } else {
                    base
                }
            })?,
            trellis_u5_decode_i8: carver.carve_scratch_bytes(
                if t >= 256 { qkv_width * hidden } else { 256 },
                256,
            )?,
            // Wave 83 / 92: `QSA_SEL_SCRATCH_MIN_BYTES` (2 MiB + 2 KiB) only when
            // `pages > 16384`, else `524_800` B (zero regression on smaller arenas),
            // never aliasing `qsa_idx_scores_f32`.
            qsa_sel_scratch: carver.carve_scratch_bytes(
                if pages > 16384 {
                    QSA_SEL_SCRATCH_MIN_BYTES
                } else {
                    524_800
                },
                256,
            )?,
            qsa_splitkv_scratch: carver.carve_scratch_bytes(2_113_536, 256)?,
            hc_pf2_w_down_bf16: carver.carve_scratch_bytes(
                if t >= 256 { EXACT_HC_LOW_RANK * hc * hidden * 2 } else { 256 },
                256,
            )?,
            hc_pf2_w_up_bf16: carver.carve_scratch_bytes(
                if t >= 256 { hc * hidden * EXACT_HC_LOW_RANK * 2 } else { 256 },
                256,
            )?,
            hc_pf2_part_f32: carver.carve_scratch_bytes(
                if t >= 256 { 4 * t * (EXACT_HC_LOW_RANK + 4) * 4 } else { 256 },
                256,
            )?,
            hc_norm_scales_f32: carver.carve_scratch_bytes(
                if t >= 512 { t * hc * 4 } else { 256 },
                256,
            )?,
            lm_head_argmax_logits: carver.carve_scratch_f32(t)?,
            lm_head_argmax_ids: carver.carve_scratch_bytes(t * 4, 256)?,
            hc_pf2_w_inj_bf16: carver.carve_scratch_bytes(
                if t >= 512 { 4 * (hc * hidden) * 2 } else { 256 },
                256,
            )?,
            lm_head_topk_logits: carver.carve_scratch_f32(t.min(32) * 64)?,
            lm_head_topk_ids: carver.carve_scratch_bytes(t.min(32) * 64 * 4, 256)?,
            qsa_page_table_dev: if shared_qsa_pool {
                carver.carve_scratch_bytes(ns * pages * 4, 256)?
            } else {
                VramSlice {
                    byte_offset: 0,
                    byte_len: 0,
                }
            },
            shared_qsa_pool,
            qsa_pool_pages: pages,
            n_seqs: ns,
            qsa_pages: pages,
        })
    }

    /// Carved byte capacity of `qsa_idx_scores_f32` (40 MiB floor when
    /// `t > 64 && qsa_pages >= 4096`; also aliased by Wave 92 `usel` after selection).
    pub const fn qsa_idx_scores_bytes(&self) -> usize {
        self.qsa_idx_scores_f32.byte_len
    }

    /// Carved byte capacity of `qsa_sel_scratch` (`QSA_SEL_SCRATCH_MIN_BYTES`
    /// when `qsa_pages > 16384`, else `524_800` B; strictly separate from `qsa_idx_scores_f32`).
    pub const fn qsa_sel_scratch_bytes(&self) -> usize {
        self.qsa_sel_scratch.byte_len
    }

    /// Total carved bytes (aligned spans), for budget checks and tests.
    pub fn total_bytes(&self) -> usize {
        self.slices()
            .iter()
            .map(|s| s.byte_offset + s.byte_len)
            .max()
            .unwrap_or(0)
    }

    /// All carved slices in carve order (overlap / alignment tests).
    /// Returns 86 slices for legacy carves (`qsa_page_table_dev.byte_len == 0`)
    /// and 87 slices for [`Self::carve_exact_shared_paged`].
    pub fn slices(&self) -> Vec<&VramSlice> {
        let mut out = Vec::with_capacity(87);
        out.extend([
            &self.gdn_state_all,
            &self.gdn_conv_state_all,
            &self.gdn_conv_bias,
            &self.gdn_a_log_f32,
            &self.gdn_dt_bias_f32,
            &self.gdn_ssm_norm_f32,
            &self.qsa_q_w_f32,
            &self.qsa_k_w_f32,
            &self.qsa_k_pages_all,
            &self.qsa_v_pages_all,
            &self.qsa_k_scales_all,
            &self.qsa_v_scales_all,
            &self.qsa_rope_cos,
            &self.qsa_rope_sin,
            &self.hc_stream,
            &self.hc_norm_bf16,
            &self.hc_z_f32,
            &self.hc_inj_f32,
            &self.hc_x_bf16,
            &self.qkv_bf16,
            &self.gdn_conv_out,
            &self.gdn_y_bf16,
            &self.gdn_ab_f32,
            &self.gdn_wy_a_bf16,
            &self.gdn_wy_g_f32,
            &self.gdn_wy_beta_f32,
            &self.qsa_k_bf16,
            &self.qsa_v_bf16,
            &self.qsa_q_normed_bf16,
            &self.norm_i8,
            &self.norm_scales,
            &self.router_ids,
            &self.router_weights,
            &self.slot_tok_ids,
            &self.qsa_positions,
            &self.qsa_slot_to_page,
            &self.qsa_selected_pages,
            &self.qsa_num_sel_pages,
            &self.moe_mid_i8,
            &self.moe_mid_scales,
            &self.moe_mid_bf16,
            &self.moe_slot_f32,
            &self.shexp_gate_f32,
            &self.shexp_down_f32,
            &self.lm_head_logits,
            &self.lm_head_ids,
            &self.lm_head_i8p_bitplanes,
            &self.lm_head_i8p_upper,
            &self.lm_head_i8p_chunk_upper,
            &self.lm_head_i8p_state,
            &self.lm_head_i8p_done,
            &self.ple_e_bf16,
            &self.ple_e_i8,
            &self.ple_e_scales,
            &self.ple_k_bf16,
            &self.ple_v_bf16,
            &self.ple_gv_bf16,
            &self.ple_gvn_bf16,
            &self.ple_conv_hist_bf16,
            &self.dfsrc_taps,
            &self.grp_exp_ids,
            &self.grp_counts,
            &self.grp_tok_ids,
            &self.grp_out_slots,
            &self.grp_weights,
            &self.moe_barrier,
            &self.hc_barrier,
            &self.moe_combined_f32,
            &self.pk_moe_barrier,
            &self.qsa_idx_blk_k_all,
            &self.qsa_idx_tail_k_all,
            &self.qsa_idx_qk_bf16,
            &self.qsa_idx_q_bf16,
            &self.qsa_idx_scores_f32,
            &self.trellis_u5_decode_i8,
            &self.qsa_sel_scratch,
            &self.qsa_splitkv_scratch,
            &self.hc_pf2_w_down_bf16,
            &self.hc_pf2_w_up_bf16,
            &self.hc_pf2_part_f32,
            &self.hc_norm_scales_f32,
            &self.lm_head_argmax_logits,
            &self.lm_head_argmax_ids,
            &self.hc_pf2_w_inj_bf16,
            &self.lm_head_topk_logits,
            &self.lm_head_topk_ids,
        ]);
        if self.qsa_page_table_dev.byte_len > 0 {
            out.push(&self.qsa_page_table_dev);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// CPU-only tests: no GPU, no real ROCm.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_hal::arena::align_up;

    /// A synthetic upload plan with the pinned Qwen4-35B-A3B shape: 40
    /// trunk layers x (the complete Wave 10 trunk tensor set + 512 expert
    /// gate_up/down entries), embedding, LM head, output HC globals, PLE
    /// value plane on layer 1, and a 5-layer DFlash2 block. The HC and PLE
    /// entries carry `layer == -1` exactly like the live `.rad` (the layer
    /// of record is the `blk.<N>.` name prefix); every other trunk entry
    /// carries its layer. Offsets are 256 B aligned and non-overlapping by
    /// construction (the planner's own contract, re-derived here).
    fn synthetic_plan(n_layers: usize, dflash_layers: usize) -> WeightUploadPlan {
        let mut placements: Vec<WeightPlacement> = Vec::new();
        let mut cursor: usize = 0;
        let mut push = |name: &str, layer: i32, expert: i32, bytes: u64, placements: &mut Vec<WeightPlacement>| {
            let off = cursor as u64;
            cursor = align_up(off as usize + bytes as usize, VRAM_ALIGN as usize);
            placements.push(WeightPlacement {
                entry_idx: placements.len(),
                name: name.to_owned(),
                layer,
                expert,
                tier: MappingTier::VramResident,
                file_offset: 0,
                bytes,
                vram_offset: Some(off),
            });
        };
        // Trunk planes (class 0, in movement-unit order: layer-major).
        for l in 0..n_layers as i32 {
            // Hyper-Connection: 8 planes per layer, `layer == -1` like the
            // live `.rad` directory.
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
                push(
                    &format!("blk.{l}.{suffix}"),
                    -1,
                    -1,
                    16_384,
                    &mut placements,
                );
            }
            // Shared expert: gate_up + down + gate.
            push(&format!("blk.{l}.ffn_gate_up_shexp.weight"), l, -1, 4_194_304, &mut placements);
            push(&format!("blk.{l}.ffn_down_shexp.weight"), l, -1, 1_048_576, &mut placements);
            push(&format!("blk.{l}.ffn_gate_shexp.weight"), l, -1, 4_096, &mut placements);
            // Router.
            push(&format!("blk.{l}.ffn_gate_inp.weight"), l, -1, 1_048_576, &mut placements);
            // The kind-specific block of the pinned schedule.
            if l % 4 == 3 {
                push(&format!("blk.{l}.attn_qg.weight"), l, -1, 33_554_432, &mut placements);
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
                    push(&format!("blk.{l}.{suffix}"), l, -1, 65_536, &mut placements);
                }
            } else {
                push(&format!("blk.{l}.ssm_inz.weight"), l, -1, 25_165_824, &mut placements);
                for suffix in [
                    "ssm_ab.weight",
                    "ssm_conv1d.weight",
                    "ssm_a_log",
                    "ssm_dt.bias",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ] {
                    push(&format!("blk.{l}.{suffix}"), l, -1, 65_536, &mut placements);
                }
            }
            if l == 1 {
                push("blk.1.ple_value.weight", -1, -1, 4_259_840, &mut placements);
            }
            // 256 routed experts x (gate_up + down).
            for e in 0..256i32 {
                push(
                    &format!("blk.{l}.ffn_gate_up_exps.{e}.weight"),
                    l,
                    e,
                    2_097_152,
                    &mut placements,
                );
                push(
                    &format!("blk.{l}.ffn_down_exps.{e}.weight"),
                    l,
                    e,
                    1_048_576,
                    &mut placements,
                );
            }
        }
        push("token_embd.weight", -1, -1, 1_017_118_720, &mut placements);
        push("output.weight", -1, -1, 1_017_118_720, &mut placements);
        push("output_hc_norm.weight", -1, -1, 16_384, &mut placements);
        push("output_hc_up.weight", -1, -1, 16_384, &mut placements);
        push("output_hc_down.weight", -1, -1, 16_384, &mut placements);
        // DFlash2 block: 14 entries per drafter layer + globals.
        for d in 0..dflash_layers as i32 {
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
                push(
                    &format!("dflash.blk.{d}.{suffix}"),
                    n_layers as i32 + d,
                    -1,
                    8_388_608,
                    &mut placements,
                );
            }
        }
        for name in ["dflash.fc.weight", "dflash.draft_head.weight", "dflash.sel_proj.weight"] {
            push(name, -1, -1, 4_194_304, &mut placements);
        }
        WeightUploadPlan {
            placements,
            vram_total_bytes: cursor as u64,
            ple_table: None,
        }
    }

    #[test]
    fn scratch_carve_is_aligned_non_overlapping_and_within_budget() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Generous batch: 64 scheduled rows (the sampled-token capacity).
        let max_t = 64;
        let mut planner = VramArenaPlanner::new(256 * 1024 * 1024);
        let layout = ActivationScratchLayout::carve(&mut planner, &cfg, max_t).expect("carve fits");

        // 37 planes, every slice 256 B aligned, zero overlap, inside 256 MiB.
        let slices = layout.slices();
        assert_eq!(slices.len(), 37, "37 transient planes");
        let mut spans: Vec<(usize, usize)> = slices
            .iter()
            .map(|s| (s.byte_offset, s.byte_offset + s.byte_len))
            .collect();
        spans.sort();
        let mut prev_end = 0usize;
        for (off, end) in &spans {
            assert_eq!(off % 256, 0, "slice at {off} is not 256 B aligned");
            assert!(*off >= prev_end, "overlap at {off} (previous end {prev_end})");
            assert!(*end <= 256 * 1024 * 1024, "slice exceeds the 256 MiB budget");
            prev_end = *end;
        }
        assert!(layout.total_bytes() <= 256 * 1024 * 1024);
        assert!(planner.used_bytes() >= layout.total_bytes());
        // Freeze contract: the carved layout is the last pre-freeze carve.
        planner.freeze();
        assert!(matches!(
            planner.carve_scratch_bytes(4, 256),
            Err(ferrite_hal::HalError::SteadyStateAlloc { .. })
        ));
    }

    #[test]
    fn gdn_state_planes_are_carved_for_at_least_32_v_heads() {
        // Wave 20: the recurrent kernel launches one block per V head and
        // writes head_count * 128 * 128 * 4 bytes per state plane. The
        // pinned fallback config carries n_v_heads = 16; the live .rad
        // carries 32. The carve floor must hold 32 heads either way, so
        // the kernel write can never cross into router_ids / grp_*.
        let need_32 = 32 * 128 * 128 * 4; // 2 MiB per plane
        let mut planner = VramArenaPlanner::new(256 * 1024 * 1024);
        let pinned = Qwen4ModelConfig::qwen4_35b_a3b();
        assert_eq!(pinned.n_v_heads, 16, "pinned fallback carries 16");
        let layout = ActivationScratchLayout::carve(&mut planner, &pinned, 5).expect("carve");
        assert!(
            layout.gdn_state_ping.byte_len >= need_32
                && layout.gdn_state_pong.byte_len >= need_32,
            "16-head config must still carve 2 MiB state planes (got {} B)",
            layout.gdn_state_pong.byte_len
        );
        // A larger container value wins over the floor.
        let wide = Qwen4ModelConfig {
            n_v_heads: 40,
            ..Qwen4ModelConfig::qwen4_35b_a3b()
        };
        let layout_wide =
            ActivationScratchLayout::carve(&mut planner, &wide, 5).expect("carve wide");
        assert_eq!(
            layout_wide.gdn_state_pong.byte_len,
            (40usize * 128 * 128 * 4).next_multiple_of(4)
        );
    }

    #[test]
    fn bindings_resolve_all_layers_experts_and_dflash2() {
        let plan = synthetic_plan(40, 5);
        let base = 0x7F00_0000_0000u64; // a plausible arena base
        let b = ModelWeightBindings::from_upload_plan(&plan, base, 40).expect("resolve");

        assert_eq!(b.resolved_layers, 40);
        assert_eq!(b.resolved_experts, 10_240, "256 experts x 40 layers");
        assert_eq!(b.dflash_layers.len(), 5);
        assert_eq!(b.embed_tokens, base + plan_vram_offset(&plan, "token_embd.weight"));
        assert_eq!(b.lm_head, base + plan_vram_offset(&plan, "output.weight"));
        assert_ne!(b.dflash_fc, 0);
        assert_ne!(b.dflash_draft_head, 0);
        assert_ne!(b.dflash_sel_proj, 0);

        for l in &b.layers {
            assert_ne!(l.hc_alpha, 0, "layer {} hc_alpha", l.layer);
            assert_ne!(l.norm_w, 0, "layer {} norm_w", l.layer);
            assert_ne!(l.attn_or_gdn_w, 0, "layer {} attn_or_gdn_w", l.layer);
            assert_ne!(l.router_w, 0, "layer {} router_w", l.layer);
            assert_ne!(l.moe_gate_up_base, 0, "layer {} moe_gate_up_base", l.layer);
            assert_ne!(l.moe_down_base, 0, "layer {} moe_down_base", l.layer);
            assert_ne!(l.shared_exp_w, 0, "layer {} shared_exp_w", l.layer);
            // 256 B alignment on every resolved address.
            for addr in [
                l.hc_alpha,
                l.norm_w,
                l.attn_or_gdn_w,
                l.router_w,
                l.moe_gate_up_base,
                l.moe_down_base,
                l.shared_exp_w,
            ] {
                assert_eq!(addr % 256, 0, "layer {} address {addr:#x} misaligned", l.layer);
            }
        }
        // PLE projection resolves on layer 1 only.
        assert!(b.layers[1].ple_proj_w.is_some());
        assert_eq!(
            b.layers[1].ple_proj_w.unwrap(),
            base + plan_vram_offset(&plan, "blk.1.ple_value.weight")
        );
        assert!(b.layers.iter().enumerate().all(|(l, x)| (l == 1) == x.ple_proj_w.is_some()));

        // QSA layers bind attn_qg, GDN layers bind ssm_inz (pinned schedule).
        assert_eq!(
            b.layers[3].attn_or_gdn_w,
            base + plan_vram_offset(&plan, "blk.3.attn_qg.weight")
        );
        assert_eq!(
            b.layers[0].attn_or_gdn_w,
            base + plan_vram_offset(&plan, "blk.0.ssm_inz.weight")
        );

        // DFlash2 layer addresses trace to their dflash.blk.N.* entries.
        assert_eq!(
            b.dflash_layers[2].attn_q,
            base + plan_vram_offset(&plan, "dflash.blk.2.attn_q.weight")
        );
        assert_eq!(
            b.dflash_layers[4].ffn_down,
            base + plan_vram_offset(&plan, "dflash.blk.4.ffn_down.weight")
        );

        // --- Wave 10 Slice B: the complete trunk tensor set. ---
        assert_eq!(b.n_experts_per_layer, 256);
        assert_eq!(b.routed_gate_up_experts.len(), 10_240);
        assert_eq!(b.routed_down_experts.len(), 10_240);
        assert_ne!(b.output_hc_norm, 0);
        assert_ne!(b.output_hc_up, 0);
        assert_ne!(b.output_hc_down, 0);
        assert_eq!(
            b.output_hc_norm,
            base + plan_vram_offset(&plan, "output_hc_norm.weight")
        );
        let gdn_count = b.layers.iter().filter(|l| l.gdn.is_some()).count();
        let qsa_count = b.layers.iter().filter(|l| l.qsa.is_some()).count();
        assert_eq!((gdn_count, qsa_count), (30, 10), "30 GDN + 10 QSA layers");
        for l in &b.layers {
            // HC: all 8 planes bound; inject/norm duplicate the legacy
            // hc_alpha / norm_w fields.
            assert_ne!(l.hc.attn_hc_down, 0);
            assert_eq!(l.hc.attn_hc_inject, l.hc_alpha);
            assert_eq!(l.hc.attn_hc_norm, l.norm_w);
            assert_ne!(l.hc.attn_hc_up, 0);
            assert_ne!(l.hc.ffn_hc_down, 0);
            assert_ne!(l.hc.ffn_hc_inject, 0);
            assert_ne!(l.hc.ffn_hc_norm, 0);
            assert_ne!(l.hc.ffn_hc_up, 0);
            assert_ne!(l.ffn_down_shexp, 0);
            assert_ne!(l.ffn_gate_shexp, 0);
            if l.layer % 4 == 3 {
                let q = l.qsa.expect("QSA block on the QSA schedule");
                assert_eq!(q.attn_qg, l.attn_or_gdn_w);
                for addr in [
                    q.attn_k,
                    q.attn_v,
                    q.attn_output,
                    q.attn_q_norm,
                    q.attn_k_norm,
                    q.qsa_qk,
                    q.qsa_q_norm,
                    q.qsa_k_norm,
                ] {
                    assert_ne!(addr, 0, "layer {} QSA plane", l.layer);
                }
            } else {
                let g = l.gdn.expect("GDN block on the GDN schedule");
                assert_eq!(g.ssm_inz, l.attn_or_gdn_w);
                for addr in [
                    g.ssm_ab,
                    g.ssm_conv1d,
                    g.ssm_a_log,
                    g.ssm_dt_bias,
                    g.ssm_norm,
                    g.ssm_out,
                ] {
                    assert_ne!(addr, 0, "layer {} GDN plane", l.layer);
                }
            }
        }
        // Expert addresses trace to their plan entries; out-of-range pairs
        // are None.
        assert_eq!(
            b.routed_gate_up_expert(2, 7).unwrap(),
            base + plan_vram_offset(&plan, "blk.2.ffn_gate_up_exps.7.weight")
        );
        assert_eq!(
            b.routed_down_expert(2, 7).unwrap(),
            base + plan_vram_offset(&plan, "blk.2.ffn_down_exps.7.weight")
        );
        assert!(b.routed_gate_up_expert(2, 256).is_none());
        assert!(b.routed_gate_up_expert(40, 0).is_none());
        // The complete synthetic binding verifies.
        b.verify_all_trunk_weights_bound().expect("complete trunk binding");
    }

    #[test]
    fn bindings_reject_missing_names_and_keep_plan_order() {
        // Wave 25B filtered-plan tolerance: a plan short of the requested
        // layers resolves the absent layers with default (zero) addresses
        // instead of failing; the globals must still be present.
        let plan = synthetic_plan(2, 1);
        let b = ModelWeightBindings::from_upload_plan(&plan, 0, 3)
            .expect("absent layers beyond the plan default to zero addresses");
        assert_eq!(b.layers.len(), 3);
        assert_eq!(b.layers[2].hc.attn_hc_inject, 0);
        assert_eq!(b.layers[2].attn_or_gdn_w, 0);

        // An empty plan missing globals (`token_embd.weight`) fails loudly.
        let empty = WeightUploadPlan {
            placements: vec![],
            vram_total_bytes: 0,
            ple_table: None,
        };
        let empty_err = ModelWeightBindings::from_upload_plan(&empty, 4096, 0).unwrap_err();
        assert!(
            matches!(&empty_err, BindingsError::MissingPlacement(n) if n == "token_embd.weight"),
            "empty plan must fail on token_embd.weight, got {empty_err}"
        );
    }

    fn plan_vram_offset(plan: &WeightUploadPlan, name: &str) -> u64 {
        plan.placements
            .iter()
            .find(|p| p.name == name)
            .and_then(|p| p.vram_offset)
            .expect("name present in the synthetic plan")
    }

    #[test]
    fn live_rad_resolves_every_layer_and_10240_experts() {
        let Ok(live_rad) = std::env::var("FERRITE_MODEL_PATH") else {
            eprintln!("skipping live .rad binding test: FERRITE_MODEL_PATH unset");
            return;
        };
        if !std::path::Path::new(&live_rad).exists() {
            eprintln!("skipping live .rad binding test: {live_rad} absent");
            return;
        }
        use ferrite_weights::RadContainer;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        let plan = ferrite_weights::WeightUploadPlan::build(&rad, 22 * (1 << 30)).expect("plan fits 22 GiB");
        let base = 0x7F00_0000_0000u64;
        let b = ModelWeightBindings::from_upload_plan(&plan, base, cfg.n_layers).expect("resolve live");

        assert_eq!(b.resolved_layers, 40, "every trunk layer resolves");
        assert_eq!(b.resolved_experts, 10_240, "all routed experts resolve");
        assert_eq!(b.dflash_layers.len(), 5, "the 5-layer DFlash2 drafter resolves");
        assert!(b.layers[1].ple_proj_w.is_some(), "PLE value plane resolves on layer 1");

        // Every resolved address is non-zero and 256 B aligned.
        for l in &b.layers {
            let addrs = [
                l.hc_alpha,
                l.norm_w,
                l.attn_or_gdn_w,
                l.router_w,
                l.moe_gate_up_base,
                l.moe_down_base,
                l.shared_exp_w,
            ]
            .into_iter()
            .chain(l.ple_proj_w);
            for addr in addrs {
                assert!(addr > base, "layer {} address {addr:#x} must sit above the base", l.layer);
                assert_eq!(addr % 256, 0, "layer {} address {addr:#x} misaligned", l.layer);
            }
        }
        assert!(b.embed_tokens > base && b.embed_tokens % 256 == 0);
        assert!(b.lm_head > base && b.lm_head % 256 == 0);
        for d in &b.dflash_layers {
            assert!(d.attn_q > base && d.attn_q % 256 == 0);
            assert!(d.ffn_gate_up > base && d.ffn_gate_up % 256 == 0);
        }
    }

    #[test]
    fn verify_all_trunk_weights_bound_rejects_unbound_bindings() {
        // Default bindings: no layers at all -> loud invariant error.
        let empty = ModelWeightBindings::default();
        assert!(matches!(
            empty.verify_all_trunk_weights_bound(),
            Err(BindingsError::Invariant(_))
        ));
        // A resolved binding verifies; zeroing one expert plane fails it.
        let plan = synthetic_plan(40, 5);
        let mut b =
            ModelWeightBindings::from_upload_plan(&plan, 0x7F00_0000_0000, 40).expect("resolve");
        b.verify_all_trunk_weights_bound().expect("complete binding");
        b.routed_down_experts[0] = 0;
        assert!(b.verify_all_trunk_weights_bound().is_err());
        // A zeroed global output HC plane fails it too.
        let plan = synthetic_plan(40, 5);
        let mut b =
            ModelWeightBindings::from_upload_plan(&plan, 0x7F00_0000_0000, 40).expect("resolve");
        b.output_hc_up = 0;
        assert!(b.verify_all_trunk_weights_bound().is_err());
    }

    #[test]
    fn live_rad_verify_all_trunk_weights_bound() {
        let Ok(live_rad) = std::env::var("FERRITE_MODEL_PATH") else {
            eprintln!("skipping live .rad verify test: FERRITE_MODEL_PATH unset");
            return;
        };
        if !std::path::Path::new(&live_rad).exists() {
            eprintln!("skipping live .rad verify test: {live_rad} absent");
            return;
        }
        use ferrite_weights::RadContainer;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        let plan = ferrite_weights::WeightUploadPlan::build(&rad, 22 * (1 << 30)).expect("plan fits 22 GiB");
        let base = 0x7F00_0000_0000u64;
        let b = ModelWeightBindings::from_upload_plan(&plan, base, cfg.n_layers).expect("resolve live");

        // The complete 40-layer trunk binding proves out on the live
        // container: 30 GDN + 10 QSA layers, 8 HC planes per layer, 3
        // shared-expert planes, the router, 256 routed experts per layer
        // and the global output HC planes.
        b.verify_all_trunk_weights_bound().expect("live trunk binding complete");
        assert_eq!(b.resolved_layers, 40);
        assert_eq!(b.n_experts_per_layer, 256);
        assert_eq!(b.routed_gate_up_experts.len(), 10_240);
        assert_eq!(b.routed_down_experts.len(), 10_240);
        let gdn = b.layers.iter().filter(|l| l.gdn.is_some()).count();
        let qsa = b.layers.iter().filter(|l| l.qsa.is_some()).count();
        assert_eq!((gdn, qsa), (30, 10), "30 GDN + 10 QSA layers on the live .rad");
        // The live `.rad` records the HC entries with layer == -1; the
        // name-prefix parse must still bind every one of them. The first
        // placement sits at offset 0, so the bound is `>= base`.
        for l in &b.layers {
            assert!(l.hc.attn_hc_down >= base, "layer {} attn_hc_down", l.layer);
            assert!(l.hc.ffn_hc_up >= base, "layer {} ffn_hc_up", l.layer);
        }
    }

    #[test]
    fn live_rad_with_rad_binds_exact_scale_addresses() {
        let Ok(live_rad) = std::env::var("FERRITE_MODEL_PATH") else {
            eprintln!("skipping live .rad scale-binding test: FERRITE_MODEL_PATH unset");
            return;
        };
        if !std::path::Path::new(&live_rad).exists() {
            eprintln!("skipping live .rad scale-binding test: {live_rad} absent");
            return;
        }
        use ferrite_weights::RadContainer;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        let plan =
            ferrite_weights::WeightUploadPlan::build(&rad, 22 * (1 << 30)).expect("plan fits 22 GiB");
        let base = 0x7F00_0000_0000u64;
        let b = ModelWeightBindings::from_upload_plan_with_rad(&plan, &rad, base, cfg.n_layers)
            .expect("resolve live device route");
        b.verify_all_trunk_weights_bound()
            .expect("device-route binding complete");

        // The repacked stream differs from the file-byte plan (the w4nl
        // down experts shrink 598,288 -> 540,672 B: per-row f32 scales
        // become per-64-K E4M3) and still fits comfortably inside the
        // 22 GiB weight budget.
        assert!(
            b.total_repacked_vram_bytes != plan.vram_total_bytes,
            "repack must change the device span (w4nl scale planes)"
        );
        assert!(
            b.total_repacked_vram_bytes <= 22 * (1 << 30),
            "repacked stream {} exceeds the 22 GiB budget",
            b.total_repacked_vram_bytes
        );

        // Zero overlap and alignment across the whole device layout.
        let mut devs: Vec<&DevicePlacementInfo> = b.device_layout.values().collect();
        devs.sort_by_key(|d| d.device_offset);
        for w in devs.windows(2) {
            let end = (w[0].device_offset + w[0].layout.device_bytes + 255) / 256 * 256;
            assert!(
                end <= w[1].device_offset,
                "device streams overlap at entry {}",
                w[0].entry_idx
            );
        }

        // Every scale-bearing entry is keyed exactly once.
        let keyed = b
            .device_layout
            .values()
            .filter(|d| d.layout.scales_offset.is_some())
            .count();
        assert!(
            keyed > 20_000,
            "live container carries >20k scale tables, got {keyed}"
        );
        assert_eq!(
            b.scale_addrs.len(),
            keyed,
            "every scale table is keyed by its codes address"
        );
        for (codes, scales) in &b.scale_addrs {
            assert!(*codes >= base && *scales >= base, "bound address below the base");
            assert_ne!(codes, scales, "scale table aliases its codes base");
        }

        // The six kernel-facing planes named in the slice spec.
        let gdn = b.layers[0].gdn.expect("layer 0 is GDN");
        let qsa = b.layers[3].qsa.expect("layer 3 is QSA");
        let cases: [(&str, u64); 6] = [
            ("blk.0.ssm_inz.weight", gdn.ssm_inz),
            ("blk.3.attn_qg.weight", qsa.attn_qg),
            ("blk.0.ffn_gate_up_exps.0.weight", b.layers[0].moe_gate_up_base),
            ("blk.0.ffn_down_exps.0.weight", b.layers[0].moe_down_base),
            ("blk.0.ffn_gate_up_shexp.weight", b.layers[0].shared_exp_w),
            ("output.weight", b.lm_head),
        ];
        for (name, codes) in cases {
            assert!(codes > base, "{name} must bind above the base");
            let p = plan.placements.iter().find(|p| p.name == name).expect(name);
            let dev = &b.device_layout[&p.entry_idx];
            let scales = b
                .scale_addr_for(codes)
                .unwrap_or_else(|| panic!("{name}: no bound scale table at {codes:#x}"));
            assert_ne!(scales, codes, "{name}: scale table aliases the codes base");
            assert!(
                scales + dev.layout.scales_bytes <= codes + dev.layout.device_bytes,
                "{name}: scale table leaves its device stream"
            );
            assert_eq!(b.scale_addr_or_fallback(codes, 7), scales);
        }
        assert_eq!(b.scale_addr_or_fallback(0xDEAD, 7), 7, "unknown codes fall back");
    }

    #[test]
    fn plan_only_route_stays_backwards_compatible() {
        let plan = synthetic_plan(40, 5);
        let b =
            ModelWeightBindings::from_upload_plan(&plan, 0x7F00_0000_0000, 40).expect("resolve");
        assert!(b.scale_addrs.is_empty(), "plan-only route binds no scale tables");
        assert!(b.device_layout.is_empty(), "plan-only route carries no device layout");
        assert_eq!(b.total_repacked_vram_bytes, plan.vram_total_bytes);
        assert_eq!(b.scale_addr_or_fallback(0xA000, 0xB000), 0xB000);
        // Wave 24B: the synthetic plan interleaves gu/dn entries per
        // expert, so the measured stride is its per-expert offset step
        // (2 MiB gate_up + 1 MiB down), not the live contiguous stride.
        assert_eq!(b.moe_gate_up_stride_bytes, 3_145_728);
        assert_eq!(b.moe_down_stride_bytes, 3_145_728);
    }

    #[test]
    fn exact_scratch_carve_is_aligned_non_overlapping_and_floored() {
        // Wave 24B: the exact layout carves 42 aligned, non-overlapping
        // planes; Wave 27A appended the 8 GPU PLE seam planes (50 total).
        // The Wave 20 V-head floor makes a 16-head config carve the same
        // 32-head state planes as the live container.
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b(); // n_v_heads = 16 -> floor 32
        let wide = Qwen4ModelConfig {
            n_v_heads: 32,
            ..Qwen4ModelConfig::qwen4_35b_a3b()
        };
        let mut planner = VramArenaPlanner::new(768 * 1024 * 1024); // Wave 75B: the 508 MiB bit-plane carve.
        let layout = ExactScratchLayout::carve_exact(&mut planner, &cfg, 8).expect("carve fits");
        let mut wide_planner = VramArenaPlanner::new(768 * 1024 * 1024);
        let wide_layout =
            ExactScratchLayout::carve_exact(&mut wide_planner, &wide, 8).expect("wide carve fits");

        assert_eq!(layout.slices().len(), 86, "86 exact planes (83 prior + 3 Wave 88)");
        assert_eq!(layout.hc_pf2_w_down_bf16.byte_len, 256, "dummy when max_t < 256");
        assert_eq!(layout.hc_pf2_w_up_bf16.byte_len, 256, "dummy when max_t < 256");
        assert_eq!(layout.hc_pf2_part_f32.byte_len, 256, "dummy when max_t < 256");
        assert_eq!(layout.hc_norm_scales_f32.byte_len, 256, "dummy when max_t < 512");
        assert_eq!(layout.hc_pf2_w_inj_bf16.byte_len, 256, "dummy when max_t < 512");
        assert!(layout.lm_head_argmax_logits.byte_len >= 8 * 4);
        assert_eq!(layout.lm_head_argmax_ids.byte_len, 8 * 4);
        assert_eq!(layout.lm_head_topk_logits.byte_len, 8 * 64 * 4);
        assert_eq!(layout.lm_head_topk_ids.byte_len, 8 * 64 * 4);
        for (off, end) in layout
            .slices()
            .iter()
            .map(|s| (s.byte_offset, s.byte_offset + s.byte_len))
        {
            assert_eq!(off % 256, 0, "slice at {off} misaligned");
            assert!(end > off, "empty slice at {off}");
        }
        // Zero overlap (sorted spans).
        let mut spans: Vec<(usize, usize)> = layout
            .slices()
            .iter()
            .map(|s| (s.byte_offset, s.byte_offset + s.byte_len))
            .collect();
        spans.sort();
        let mut prev_end = 0usize;
        for (off, end) in &spans {
            assert!(*off >= prev_end, "overlap at {off} (previous end {prev_end})");
            prev_end = *end;
        }

        // The floor: 30 GDN layers x 32 heads x 128 x 128 f32, identical
        // for the 16-head config and the live 32-head container.
        let state_bytes = 30 * 32 * 128 * 128 * 4;
        assert_eq!(layout.gdn_state_all.byte_len as usize, state_bytes);
        assert_eq!(wide_layout.gdn_state_all.byte_len as usize, state_bytes);
        assert_eq!(layout.total_bytes(), wide_layout.total_bytes());
        // 10 QSA layers x 256 pages x 2 heads x 4 slots x 256 i8.
        assert_eq!(
            layout.qsa_k_pages_all.byte_len as usize,
            10 * 256 * 2 * 4 * 256
        );
        // Wave 27A PLE plane geometry: [T, 2048] bf16 gather plane and the
        // t-independent [9, 8192] bf16 conv history (144 KiB).
        assert_eq!(layout.ple_e_bf16.byte_len as usize, 8 * 2048 * 2);
        assert_eq!(layout.ple_e_i8.byte_len as usize, 8 * 2048);
        assert_eq!(layout.ple_e_scales.byte_len as usize, 8 * 16 * 4);
        assert_eq!(layout.ple_k_bf16.byte_len as usize, 8 * 8192 * 2);
        assert_eq!(layout.ple_v_bf16.byte_len as usize, 8 * 2048 * 2);
        assert_eq!(layout.ple_conv_hist_bf16.byte_len as usize, 9 * 8192 * 2);
        // The colf companions are gone (the kernels take nullptr): the
        // whole exact layout at the prefill chunk cap stays under 96 MiB.
        assert!(
            layout.total_bytes() <= 640 * 1024 * 1024,
            "exact scratch {} B exceeds 640 MiB (Wave 75B adds the 508 MiB bit-plane carve)",
            layout.total_bytes()
        );

        let mut p256 = VramArenaPlanner::new(2usize << 30);
        let l256 = ExactScratchLayout::carve_exact(&mut p256, &cfg, 256).expect("t=256 carve fits");
        assert_eq!(l256.hc_pf2_w_down_bf16.byte_len, 4_194_304, "4 MiB hc_pf2_w_down_bf16 at T>=256");
        assert_eq!(l256.hc_pf2_w_up_bf16.byte_len, 4_194_304, "4 MiB hc_pf2_w_up_bf16 at T>=256");
        assert_eq!(
            l256.hc_pf2_part_f32.byte_len,
            4 * 256 * (EXACT_HC_LOW_RANK + 4) * 4,
            "hc_pf2_part_f32 at T>=256"
        );
        assert_eq!(l256.hc_norm_scales_f32.byte_len, 256, "dummy when max_t < 512");
        assert_eq!(l256.hc_pf2_w_inj_bf16.byte_len, 256, "dummy when max_t < 512");

        let mut p512 = VramArenaPlanner::new(2usize << 30);
        let l512 = ExactScratchLayout::carve_exact(&mut p512, &cfg, 512).expect("t=512 carve fits");
        assert_eq!(
            l512.hc_norm_scales_f32.byte_len,
            512 * cfg.hc_count * 4,
            "hc_norm_scales_f32 at T>=512"
        );
        assert_eq!(
            l512.hc_pf2_w_inj_bf16.byte_len,
            4 * cfg.hc_count * cfg.hidden_size * 2,
            "hc_pf2_w_inj_bf16 at T>=512"
        );
        assert_eq!(l512.lm_head_argmax_logits.byte_len, 512 * 4);
        assert_eq!(l512.lm_head_argmax_ids.byte_len, 512 * 4);
        assert_eq!(l512.lm_head_topk_logits.byte_len, 32 * 64 * 4);
        assert_eq!(l512.lm_head_topk_ids.byte_len, 32 * 64 * 4);
        assert!(!l512.shared_qsa_pool);
        assert_eq!(l512.qsa_page_table_dev, VramSlice { byte_offset: 0, byte_len: 0 });
        assert_eq!(l512.qsa_pool_pages, EXACT_QSA_MAX_PAGES);
    }

    #[test]
    fn live_rad_measures_the_trellis_u4_family_strides() {
        let Ok(live_rad) = std::env::var("FERRITE_MODEL_PATH") else {
            eprintln!("skipping live .rad stride test: FERRITE_MODEL_PATH unset");
            return;
        };
        if !std::path::Path::new(&live_rad).exists() {
            eprintln!("skipping live .rad stride test: {live_rad} absent");
            return;
        }
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        let plan =
            WeightUploadPlan::build(&rad, 22 * (1 << 30)).expect("plan fits 22 GiB");
        let b = ModelWeightBindings::from_upload_plan_with_rad(&plan, &rad, 0x7F00_0000_0000, cfg.n_layers)
            .expect("resolve live device route");
        // The live container places every routed expert's repacked
        // TrellisU4 stream back-to-back: the measured stride IS the
        // kernel's exp_stride_bytes (parity T24 pins).
        assert_eq!(b.moe_gate_up_stride_bytes, 1_052_672, "gate_up stride");
        assert_eq!(b.moe_down_stride_bytes, 532_480, "down stride (Wave 24A)");
    }

    /// Wave 78A: at the live container's 655,360-token max context the
    /// QSA INT8 KV pool (10 layers x 163,840 pages x 2 KV heads x 4
    /// slots x 256 i8 + per-slot f32 scales) stays under 7.0 GiB, so the
    /// 31.8 GiB R9700 keeps > 2.5 GiB headroom beside the 22.1 GiB
    /// weight footprint.
    #[test]
    fn exact_scratch_640k_qsa_pool_fits_under_7gib() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let pages = qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT);
        assert_eq!(pages, 163_840, "655,360 tokens / 4-slot pages");
        let mut planner = VramArenaPlanner::new(usize::MAX);
        let layout =
            ExactScratchLayout::carve_exact_batched(&mut planner, &cfg, 8, 1, pages).expect("640K carve fits");
        assert_eq!(layout.qsa_pages, pages, "the layout records its carved capacity");
        // Exact geometry: 10 QSA layers x pages x 2 KV heads x 4 slots.
        assert_eq!(layout.qsa_k_pages_all.byte_len, 10 * 163_840 * 2 * 4 * 256);
        assert_eq!(layout.qsa_v_pages_all.byte_len, 10 * 163_840 * 2 * 4 * 256);
        // Default i8 mode: 1 f32 per slot (reclaims +100.0 MiB vs the i4r 2-f32 plane).
        assert_eq!(layout.qsa_k_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4);
        assert_eq!(layout.qsa_v_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4);
        let pool: u64 = [
            &layout.qsa_k_pages_all,
            &layout.qsa_v_pages_all,
            &layout.qsa_k_scales_all,
            &layout.qsa_v_scales_all,
        ]
        .iter()
        .map(|s| s.byte_len as u64)
        .sum();
        let pool_gib = pool as f64 / (1u64 << 30) as f64;
        assert!(pool < 7 << 30, "640K QSA pool {pool} B ({pool_gib:.3} GiB) exceeds 7.0 GiB");
        // 31.8 GiB R9700 minus the 22.1 GiB weight footprint minus the
        // pool: the long-context serving headroom required (> 2.5 GiB).
        let headroom_gib = 31.8 - 22.1 - pool_gib;
        assert!(headroom_gib > 2.5, "R9700 headroom {headroom_gib:.3} GiB <= 2.5 GiB");
        eprintln!("w78a: 640K QSA pool {pool} B = {pool_gib:.3} GiB, R9700 headroom {headroom_gib:.3} GiB");
    }

    /// Wave 78A: the on-the-fly RoPE formula is bit-identical to the
    /// static table builder below the table bound (pos 0 / 17 / 4095) and
    /// stays finite and unit-magnitude at the 640K positions (655,360 /
    /// 655,359) where only the on-the-fly branch runs.
    #[test]
    fn rope_static_table_matches_on_the_fly_formula() {
        let theta = 1.0e7f32; // the live .rad rope_theta
        for pos in [0u32, 17, 4095] {
            for i in 0..32 {
                // The historical inline table formula, verbatim.
                let freq = 1.0f32 / theta.powf((2 * i) as f32 / 64.0);
                assert_eq!(rope_cos_at(pos, theta, i), (pos as f32 * freq).cos(), "cos pos {pos} freq {i}");
                assert_eq!(rope_sin_at(pos, theta, i), (pos as f32 * freq).sin(), "sin pos {pos} freq {i}");
            }
        }
        for pos in [65_536u32, 655_359] {
            for i in 0..32 {
                let c = rope_cos_at(pos, theta, i);
                let s = rope_sin_at(pos, theta, i);
                assert!(c.is_finite() && s.is_finite(), "pos {pos} freq {i}: non-finite ({c}, {s})");
                assert!(c * c + s * s > 0.999 && c * c + s * s < 1.001, "pos {pos} freq {i}: c^2+s^2 = {}", c * c + s * s);
            }
        }
    }

    /// Wave 79C: the device FAST exp2f RoPE frequency form
    /// (`freq(i) = exp2f(i * (-log2(theta)/32))` + `sincosf`, mirrored by
    /// `qsa_rope_freq_step` in `ferrite_qknorm_rope_kv.hip`) stays within 1e-6
    /// RELATIVE of the host table's powf form for every frequency.
    /// cos/sin accuracy: absolute <= 1e-6 at small positions; at the table
    /// bound the frequency delta is amplified by the angle itself
    /// (|d sin| <= pos * freq * rel_err), so the bound there is
    /// argument-relative. Every on-the-fly value then passes the bf16 store
    /// seam (relative ulp 4e-3), which dominates the delta downstream.
    /// At the 640K positions the values stay finite and unit-magnitude.
    #[test]
    fn rope_exp2_freq_matches_powf_within_1e6() {
        for theta in [1.0e7f32, 5.0e6f32, 1.0e6f32] {
            let step = -theta.log2() * (1.0f32 / 32.0f32);
            for i in 0..32usize {
                let ref_freq = rope_freq(i, theta);
                let fast = ((i as f32) * step).exp2();
                if i == 0 {
                    assert_eq!(fast, 1.0, "freq 0 must be exact for theta {theta}");
                }
                let rel = (fast - ref_freq).abs() / ref_freq.abs().max(1e-30);
                assert!(rel <= 1e-6, "theta {theta} freq {i}: powf {ref_freq:e} vs exp2f {fast:e} rel {rel:e} > 1e-6");
            }
            for pos in [0u32, 17] {
                for i in 0..32usize {
                    let fast = ((i as f32) * step).exp2();
                    let (s, c) = (pos as f32 * fast).sin_cos();
                    let dc = (c - rope_cos_at(pos, theta, i)).abs();
                    let ds = (s - rope_sin_at(pos, theta, i)).abs();
                    assert!(dc <= 1e-6 && ds <= 1e-6, "pos {pos} freq {i}: |dcos| {dc:e} |dsin| {ds:e} > 1e-6");
                }
            }
            // Table bound: argument-scaled bound (angle amplification).
            for i in 0..32usize {
                let ref_freq = rope_freq(i, theta);
                let fast = ((i as f32) * step).exp2();
                let bound = 1e-6 + 4095.0f32 * ref_freq * 2e-6;
                let (s, c) = (4095.0f32 * fast).sin_cos();
                let dc = (c - rope_cos_at(4095, theta, i)).abs();
                let ds = (s - rope_sin_at(4095, theta, i)).abs();
                assert!(dc <= bound && ds <= bound,
                    "pos 4095 freq {i}: |dcos| {dc:e} |dsin| {ds:e} > bound {bound:e}");
            }
        }
        // 640K positions (on-the-fly branch only): finite + unit magnitude.
        let theta = 1.0e7f32;
        let step = -theta.log2() * (1.0f32 / 32.0f32);
        for pos in [4096u32, 31_199, 655_359] {
            for i in 0..32 {
                let (s, c) = (pos as f32 * ((i as f32) * step).exp2()).sin_cos();
                assert!(c.is_finite() && s.is_finite(), "pos {pos} freq {i}: non-finite");
                assert!((c * c + s * s - 1.0).abs() < 1e-3, "pos {pos} freq {i}: c^2+s^2 drift");
            }
        }
    }

    /// Wave 79C: the drafter compile-time-constant form (theta = 1e7,
    /// n_rot = 128 -> 64 frequencies, `kDfRopeFreqStep` hardcoded in
    /// `ferrite_dflash2_drafter.hip`) stays within 1e-6 relative of the powf
    /// table formula the runner builder uses.
    #[test]
    fn drafter_rope_exp2_freq_matches_powf_within_1e6() {
        let theta = 1.0e7f32; // draft.rope_theta (DF_ROPE_THETA)
        let step = -0.36333587765693665f32; // kDfRopeFreqStep
        let formula = -theta.log2() / 64.0f32;
        assert!((step - formula).abs() <= 1e-6 * formula.abs(),
            "kDfRopeFreqStep {step:e} != -log2(theta)/64 {formula:e}");
        for i in 0..64usize {
            let ref_freq = 1.0f32 / theta.powf((2 * i) as f32 / 128.0);
            let fast = ((i as f32) * step).exp2();
            if i == 0 {
                assert_eq!(fast, 1.0);
            }
            let rel = (fast - ref_freq).abs() / ref_freq.abs().max(1e-30);
            assert!(rel <= 1e-6, "drafter freq {i}: powf {ref_freq:e} vs exp2f {fast:e} rel {rel:e} > 1e-6");
        }
    }

    /// Wave 78A: every position of the 640K window maps to a legal page
    /// (`pos / 4 < 163,840`) and a prefix selection that never exceeds the
    /// 512-entry `selected_pages` stride — no OOB when more than 512 pages
    /// exist behind the query.
    #[test]
    fn qsa_page_mapping_bounds_at_640k() {
        let pages = qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT);
        let sel = EXACT_QSA_SELECTED_STRIDE;
        assert_eq!(sel, 512);
        let mut max_page = 0u32;
        let mut max_nsel = 0u32;
        for pos in 0..EXACT_QSA_MAX_CONTEXT as u32 {
            let (page, n_sel) = qsa_page_mapping(pos, sel);
            assert_eq!(page, pos / 4, "page at pos {pos}");
            assert!(page < pages as u32, "pos {pos}: page {page} past the {pages}-page pool");
            assert!(n_sel <= sel as u32, "pos {pos}: n_sel {n_sel} past the {sel}-entry selection");
            assert!(n_sel >= 1, "pos {pos}: empty selection");
            max_page = max_page.max(page);
            max_nsel = max_nsel.max(n_sel);
        }
        assert_eq!(max_page, 163_839, "the last position maps to the last page");
        assert_eq!(max_nsel, 512, "the window saturates at 512 selected pages");
        // The staging prefix ids are 0..n_sel, so every selected id is a
        // legal page id for every position.
        assert!(max_nsel as u32 <= pages as u32);
    }

    /// Wave 79A: sink + most-recent 512-page selection preserves bit-identical
    /// `0..total_pages` for `pos <= 2047`, and switches cleanly at `pos >= 2048`
    /// to 16 attention-sink pages (`0..16`) + 496 most-recent pages ending at
    /// `pos / 4`, strictly ascending with zero duplicates across 2K -> 640K.
    #[test]
    fn qsa_fill_selected_pages_sink_plus_recent() {
        let sel = EXACT_QSA_SELECTED_STRIDE;
        let max_pages = qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT) as i32;
        assert_eq!(sel, 512);
        assert_eq!(QSA_SINK_PAGES, 16);

        // Short context (pos <= 2047): 100% bit-identical to 0..total_pages.
        for pos in [0u32, 3, 4, 2047] {
            let mut buf = vec![-1i32; sel];
            let n = qsa_fill_selected_pages(pos, sel, &mut buf);
            let total = (pos as usize + 1).div_ceil(EXACT_QSA_PAGE_SLOTS);
            assert_eq!(n as usize, total, "pos {pos}");
            let expected: Vec<i32> = (0..total as i32).collect();
            assert_eq!(&buf[..total], expected.as_slice(), "pos {pos} prefix");
            assert!(buf[total..].iter().all(|&v| v == -1), "pos {pos} no OOB writes");
        }

        // Long context (pos >= 2048): 16 sink pages + 496 most-recent pages.
        for pos in [2048u32, 31_199, 655_359] {
            let mut buf = vec![-1i32; sel];
            let n = qsa_fill_selected_pages(pos, sel, &mut buf);
            assert_eq!(n as usize, sel, "pos {pos} saturates at {sel}");
            let sink_expected: Vec<i32> = (0..16).collect();
            assert_eq!(&buf[..16], sink_expected.as_slice(), "pos {pos} sink pages");
            assert_eq!(buf[sel - 1], (pos / 4) as i32, "pos {pos} ends at current page");
            let total = (pos as usize + 1).div_ceil(EXACT_QSA_PAGE_SLOTS);
            let recent_start = (total - (sel - 16)) as i32;
            assert_eq!(buf[16], recent_start, "pos {pos} recent window start");
            for w in buf.windows(2) {
                assert!(w[0] < w[1], "pos {pos} must be strictly ascending without duplicates: {:?}", w);
            }
            assert!(
                buf.iter().all(|&p| p >= 0 && p < max_pages),
                "pos {pos} all selected pages in [0, {max_pages})"
            );
        }
    }

    /// Wave 92: `qsa_idx_scores_f32` enforces a 40 MiB floor ONLY for
    /// `t > 64 && qsa_pages >= 4096` (keeping small-`T` fixtures tight while
    /// raising 180K prefill `win_max` from 64 to >= 224 and adding 0 B at 640K),
    /// `qsa_sel_scratch` provides >= 2 MiB only for `qsa_pages > 16384` (else
    /// 524,800 B) with zero aliasing against `qsa_idx_scores_f32`, and 640K +
    /// T=2048 total scratch fits comfortably inside R9700 31.86 GiB VRAM.
    #[test]
    fn exact_scratch_w92_qsa_scores_floor_and_sel_scratch_budget() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();

        // Below 4096 pages: no 40 MiB floor applied; sel_scratch stays 524,800 B.
        let mut p_small = VramArenaPlanner::new(usize::MAX);
        let l_small = ExactScratchLayout::carve_exact_batched(&mut p_small, &cfg, 2048, 1, 256)
            .expect("256-page carve");
        assert_eq!(l_small.qsa_idx_scores_bytes(), 64 * 256 * 4);
        assert_eq!(l_small.qsa_sel_scratch_bytes(), 524_800);

        // At 180K pages with T <= 64 (e.g. T=16 spec fixture): no 40 MiB floor applied.
        let pages_180k = 180 * 1024 / EXACT_QSA_PAGE_SLOTS; // 46,080 pages
        let mut p_small_t = VramArenaPlanner::new(usize::MAX);
        let l_small_t =
            ExactScratchLayout::carve_exact_batched(&mut p_small_t, &cfg, 16, 1, pages_180k)
                .expect("180K T=16 carve");
        assert_eq!(l_small_t.qsa_idx_scores_bytes(), 16 * pages_180k * 4);
        assert!(l_small_t.qsa_sel_scratch_bytes() >= QSA_SEL_SCRATCH_MIN_BYTES);

        // At 4096 pages (16K ctx) with T > 64: 40 MiB floor applies; sel_scratch stays 524,800 B (<= 16384 pages).
        let mut p_4k = VramArenaPlanner::new(usize::MAX);
        let l_4k = ExactScratchLayout::carve_exact_batched(&mut p_4k, &cfg, 2048, 1, 4096)
            .expect("4096-page carve");
        assert_eq!(l_4k.qsa_idx_scores_bytes(), 40 * 1024 * 1024);
        assert_eq!(l_4k.qsa_sel_scratch_bytes(), 524_800);

        // At 180K ctx (46,080 pages > 16384) with T=2048: win_max rises from 64 to 227 (>= 224), sel_scratch >= 2 MiB.
        let mut p_180k = VramArenaPlanner::new(usize::MAX);
        let l_180k = ExactScratchLayout::carve_exact_batched(&mut p_180k, &cfg, 2048, 1, pages_180k)
            .expect("180K carve");
        assert_eq!(l_180k.qsa_idx_scores_bytes(), 40 * 1024 * 1024);
        assert!(l_180k.qsa_sel_scratch_bytes() >= QSA_SEL_SCRATCH_MIN_BYTES);
        let win_max_180k = l_180k.qsa_idx_scores_bytes() / (pages_180k * 4);
        assert!(
            win_max_180k >= 224,
            "180K win_max = {win_max_180k} < 224"
        );

        // At 640K ctx (163,840 pages) with T=2048: 64 * 163,840 * 4 == 40 MiB exactly (0 extra VRAM for scores).
        let pages_640k = qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT);
        let mut p_640k = VramArenaPlanner::new(usize::MAX);
        let l_640k = ExactScratchLayout::carve_exact_batched(&mut p_640k, &cfg, 2048, 1, pages_640k)
            .expect("640K T=2048 carve");
        assert_eq!(l_640k.qsa_idx_scores_bytes(), 64 * pages_640k * 4);
        assert_eq!(l_640k.qsa_idx_scores_bytes(), 40 * 1024 * 1024);
        assert!(l_640k.qsa_sel_scratch_bytes() >= 2 * 1024 * 1024 + 2048);

        // Verify non-aliasing between qsa_idx_scores_f32 and qsa_sel_scratch.
        let s_lo = l_640k.qsa_idx_scores_f32.byte_offset;
        let s_hi = s_lo + l_640k.qsa_idx_scores_bytes();
        let sel_lo = l_640k.qsa_sel_scratch.byte_offset;
        let sel_hi = sel_lo + l_640k.qsa_sel_scratch_bytes();
        assert!(s_hi <= sel_lo || sel_hi <= s_lo, "qsa_idx_scores_f32 and qsa_sel_scratch overlap");

        // R9700 31.86 GiB budget check: weights (22.1 GiB) + 640K T=2048 ExactScratchLayout
        // must fit inside 31.86 GiB with headroom.
        let total_gib = l_640k.total_bytes() as f64 / (1u64 << 30) as f64;
        let r9700_headroom_gib = 31.86 - 22.1 - total_gib;
        assert!(
            r9700_headroom_gib > 1.5,
            "640K T=2048 scratch {total_gib:.3} GiB leaves only {r9700_headroom_gib:.3} GiB on R9700"
        );
        eprintln!(
            "w92: 180K win_max={win_max_180k}, 640K T=2048 total_scratch={total_gib:.3} GiB, R9700_headroom={r9700_headroom_gib:.3} GiB"
        );
    }

    /// Wave 97 / v0.2: `carve_exact_shared_paged` with `n_seqs = 4`,
    /// `max_batch = 2048`, and `pool_pages = 163,840` (full 655,360-token shared
    /// context) carves 87 aligned, non-overlapping slices with a single 1x QSA
    /// KV + block-key pool, a `[4, 163840]` u32 page table, 4x per-sequence
    /// GDN/conv/PLE/tail state, 32-row top-64 LM-head readback scratch, and
    /// fits comfortably under 30.5 GiB total VRAM on a 31.8 GiB R9700.
    #[test]
    fn exact_shared_paged_c4_640k_fits_32gib_vram() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let pool_pages = 163_840usize;
        assert_eq!(pool_pages, qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT));
        let mut planner = VramArenaPlanner::new(usize::MAX);
        let layout = ExactScratchLayout::carve_exact_shared_paged(
            &mut planner,
            &cfg,
            2048,
            4,
            pool_pages,
        )
        .expect("C=4 640K shared paged carve fits");

        assert!(layout.shared_qsa_pool);
        assert_eq!(layout.n_seqs, 4);
        assert_eq!(layout.qsa_pages, pool_pages);
        assert_eq!(layout.qsa_pool_pages, pool_pages);

        let slices = layout.slices();
        assert_eq!(slices.len(), 87, "86 standard planes + qsa_page_table_dev");
        let mut spans: Vec<(usize, usize)> = slices
            .iter()
            .map(|s| (s.byte_offset, s.byte_offset + s.byte_len))
            .collect();
        spans.sort();
        let mut prev_end = 0usize;
        for (off, end) in &spans {
            assert_eq!(off % 256, 0, "slice at {off} misaligned");
            assert!(*end > *off, "empty slice at {off}");
            assert!(*off >= prev_end, "overlap at {off} (previous end {prev_end})");
            prev_end = *end;
        }

        // Shared physical QSA pool is 1x (NOT 4x).
        assert_eq!(layout.qsa_k_pages_all.byte_len, 10 * 163_840 * 2 * 4 * 256);
        assert_eq!(layout.qsa_v_pages_all.byte_len, 10 * 163_840 * 2 * 4 * 256);
        // Paged mode requires i8: 1 f32 per slot.
        assert_eq!(layout.qsa_k_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4);
        assert_eq!(layout.qsa_v_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4);
        assert_eq!(layout.qsa_idx_blk_k_all.byte_len, 10 * 163_840 * 128 * 2);
        // Device page table: [4, 163_840] u32.
        assert_eq!(layout.qsa_page_table_dev.byte_len, 4 * 163_840 * 4);
        // Per-sequence recurrent / conv / PLE / indexer-tail planes are 4x.
        assert_eq!(layout.gdn_state_all.byte_len, 30 * 4 * 32 * 128 * 128 * 4);
        assert_eq!(layout.gdn_conv_state_all.byte_len, 30 * 4 * 3 * 8192 * 2);
        assert_eq!(layout.ple_conv_hist_bf16.byte_len, 4 * 9 * 8192 * 2);
        assert_eq!(layout.qsa_idx_tail_k_all.byte_len, 10 * 4 * 16 * 128 * 2);
        // Windowed score buffer stays 40 MiB even at max_batch=2048, pool_pages=163_840.
        assert_eq!(layout.qsa_idx_scores_bytes(), 40 * 1024 * 1024);
        // Top-64 LM-head readback widened to 32 rows for C=4, block_len=8 (T=32).
        assert_eq!(layout.lm_head_topk_logits.byte_len, 32 * 64 * 4);
        assert_eq!(layout.lm_head_topk_ids.byte_len, 32 * 64 * 4);

        let scratch_gib = layout.total_bytes() as f64 / (1u64 << 30) as f64;
        let weights_gib = 20.04;
        let fp16_spec_snaps_gib = 0.88;
        let dflash2_gib = 0.15;
        let total_vram_gib = scratch_gib + weights_gib + fp16_spec_snaps_gib + dflash2_gib;
        let headroom_gib = 31.8 - total_vram_gib;
        eprintln!(
            "w97: C=4 640K shared paged scratch={} B ({scratch_gib:.3} GiB), total_vram={total_vram_gib:.3} GiB, R9700_headroom={headroom_gib:.3} GiB",
            layout.total_bytes()
        );
        assert!(
            total_vram_gib < 30.5,
            "C=4 640K total VRAM {total_vram_gib:.3} GiB (scratch {scratch_gib:.3} GiB) >= 30.5 GiB"
        );
        assert!(
            headroom_gib > 1.3,
            "C=4 640K R9700 headroom {headroom_gib:.3} GiB <= 1.3 GiB"
        );
    }

    #[test]
    fn i8_and_idle_lora_reclaim_expected_vram_while_i4r_and_lora_opt_in_work() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let pages = qsa_pages_for_max_context(EXACT_QSA_MAX_CONTEXT);

        // 1. ActivationScratchLayout at T=2048: idle LoRA=false saves 82.53 MiB,
        //    i8 saves 128 KiB on qsa_{k,v}_scales vs i4r.
        let mut p_idle = VramArenaPlanner::new(usize::MAX);
        let a_idle = ActivationScratchLayout::carve_with_options(
            &mut p_idle,
            &cfg,
            2048,
            ferrite_kv::KvDtype::I8,
            false,
        )
        .unwrap();
        assert_eq!(a_idle.lora_side_branch.byte_len, 0);

        let mut p_lora = VramArenaPlanner::new(usize::MAX);
        let a_lora = ActivationScratchLayout::carve_with_options(
            &mut p_lora,
            &cfg,
            2048,
            ferrite_kv::KvDtype::I4R,
            true,
        )
        .unwrap();
        assert_eq!(
            a_lora.lora_side_branch.byte_len,
            LORA_DESC_BYTES + LORA_A_BYTES + LORA_B_BYTES + 2048 * LORA_MAX_IN * 4 + LORA_MAX_OUT * 4 + 256
        );
        let lora_saved = a_lora.lora_side_branch.byte_len;
        assert_eq!(lora_saved, 36_798_720); // 35.09 MiB (fold-in-place, 16-word desc, 4096-wide in + 256 B loss tail)
        let act_scale_saved = (a_lora.qsa_k_scales.byte_len - a_idle.qsa_k_scales.byte_len)
            + (a_lora.qsa_v_scales.byte_len - a_idle.qsa_v_scales.byte_len);
        assert_eq!(act_scale_saved, 131_072); // 0.125 MiB

        // 2. ExactScratchLayout at 640K: i4r doubles qsa_{k,v}_scales_all,
        //    while i8 reclaims 100.0 MiB (+ 0.125 MiB above = 100.13 MiB).
        let mut p_e_i8 = VramArenaPlanner::new(usize::MAX);
        let e_i8 = ExactScratchLayout::carve_exact_batched_with_kv_dtype(
            &mut p_e_i8,
            &cfg,
            2048,
            1,
            pages,
            ferrite_kv::KvDtype::I8,
        )
        .unwrap();
        let mut p_e_i4r = VramArenaPlanner::new(usize::MAX);
        let e_i4r = ExactScratchLayout::carve_exact_batched_with_kv_dtype(
            &mut p_e_i4r,
            &cfg,
            2048,
            1,
            pages,
            ferrite_kv::KvDtype::I4R,
        )
        .unwrap();
        assert_eq!(e_i4r.qsa_k_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4 * 2);
        assert_eq!(e_i4r.qsa_v_scales_all.byte_len, 10 * 163_840 * 2 * 4 * 4 * 2);
        let exact_scale_saved = (e_i4r.qsa_k_scales_all.byte_len - e_i8.qsa_k_scales_all.byte_len)
            + (e_i4r.qsa_v_scales_all.byte_len - e_i8.qsa_v_scales_all.byte_len);
        assert_eq!(exact_scale_saved, 104_857_600); // 100.00 MiB
        let total_reclaimed = lora_saved + act_scale_saved + exact_scale_saved;
        assert_eq!(total_reclaimed, 141_787_392); // 135.22 MiB (fold-in-place LoRA + 256 B zero-alloc TTT loss tail)
    }
}
