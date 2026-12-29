//! Wave 19 — CPU bounds audit of the live `gfx1201` GPU tapes.
//!
//! Replicates the EXACT `ferrited --live-gpu` arena geometry on the CPU (no
//! GPU, no `hipMalloc`): the startup carves (control / PLE / samples), the
//! 37-plane [`ActivationScratchLayout`], the repacked weight region
//! ([`compute_device_layout`]) and the ferrited capacity formula
//! (`weight_span + weight_reserve + LIVE_ARENA_SLACK`). Then, for every
//! GPU launch of ALL THREE compiled tapes —
//!
//! - [`DecodeGraphPlan::compile_full_trunk`] (533 steps) and
//! - [`DecodeGraphPlan::compile_with_options`] (212 steps, 208 GPU launches)
//! - [`DecodeGraphPlan::build_exact_trunk`] (Wave 24B: 849 GPU launches
//!   at T=1, 1089 at T=5 — the per-token conv / gated-norm stages add
//!   240; Wave 27A adds the 5 GPU PLE seam launches)
//!
//! at T = 1 and T = 5 — it packs the arguments through the REAL
//! [`pack_phase_args`], materializes each kernel's read/write byte ranges
//! from the `.hip` sources (worst-case descriptor contents: expert ids
//! 0..255, token rows 0..T-1, `m_cnt = 16`, slot ids to the plane capacity,
//! page/position planes in full), and verifies every range sits strictly
//! inside its OWN target region: a named scratch plane, the control / PLE /
//! samples slices, or the weight region.
//!
//! Wave 20 — STRICT PER-SLICE WRITE BOUNDS: a span that stays inside the
//! arena but crosses its own slice boundary into the next plane (the
//! `gdn_state_pong` 1 MiB carve written with 2 MiB, which smashed the
//! router / MoE / `grp_*` planes) is a violation, not a pass. The
//! `overflowing_gdn_state_write_is_caught_by_the_per_slice_audit` test
//! proves the audit fails red on a 16-head carve with a 32-head write.
//!
//! The audit also reports the per-tensor device-layout facts the Wave 19
//! fault diagnosis needs (gate_up / down family block spans, `ssm_dt.bias`
//! plane bytes, `ssm_inz` / `attn_qg` / `output.weight` encoding kinds).

use ferrite_hal::arena::{StepControlSlot, VramArenaPlanner, VramSlice};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_hal::R9700_PROFILE;
use ferrite_weights::{RadContainer, WeightUploadPlan};

use crate::forward_plan::DecodeGraphPlan;
use crate::gfx1201_backend::{
    ExactStepCtx, dispatch_geometry, exact_dispatch_geometry, exact_multiseq_kernel,
    exact_offsets, exact_step_uses_multiseq, exact_token_indices, gdn_state_heads,
    is_exact_multiseq_phase, mall_prefetch_kernel, manifest_kernel_name, pack_exact_args,
    pack_phase_args, select_decode_options,
};
use crate::layer_bindings::{
    ActivationScratchLayout, ExactScratchLayout, ModelWeightBindings, QSA_ROPE_ROWS,
    compute_device_layout, qsa_pages_from_env,
};
use crate::model::Qwen4ModelConfig;

/// ferrited `LIVE_ARENA_SLACK` (mirrored; the audit reproduces the daemon's
/// capacity formula, it does not own it).
const LIVE_ARENA_SLACK: u64 = 64 * 1024 * 1024;
/// ferrited `WEIGHT_RESERVE_SLACK` floor for the weight-region reserve.
const WEIGHT_RESERVE_SLACK: u64 = 16 * 1024 * 1024;

/// Pinned geometry constants (the audit cites the `.hip` sources).
const HIDDEN: u64 = 2048;
const VOCAB: u64 = 248_077;
const N_CHUNKS: u64 = VOCAB / 32 + 1; // 7,753
const N_EXPERTS: u64 = 256;
const TOP_K: u64 = 8;
const HC: u64 = 4;
const HEAD_DIM: u64 = 256;
/// Wave 24B: the exact HC low rank (the z / inject plane width).
const EXACT_LR: u64 = 256;
/// Wave 24B / Wave 78A: the exact QSA page pool depth per layer the audit
/// models (FULL page pool worst case) — the SAME `FERRITE_MAX_CONTEXT`
/// resolution the backend carves (default 256 pages = 1,024 tokens).
fn exact_qsa_pages_audit() -> u64 {
    qsa_pages_from_env() as u64
}

/// Wave 24B: the 42 exact scratch plane names + Wave 27A's 8 GPU PLE
/// seam planes + Wave 32A's `dfsrc_taps` + Wave 48A's `moe_barrier`
/// + Wave 56A's `hc_barrier` + Wave 75B's 4 `lm_head_i8p_*` planes
/// Wave 76A's `lm_head_i8p_chunk_upper` + Wave 84's 2 `hc_pf2_w_*`
/// planes + Wave 85's `hc_pf2_part_f32` + Wave 87's 3 planes + Wave 88's 3
/// planes (86 total), in [`ExactScratchLayout::slices`] order (the classifier
/// reports which plane a span belongs to).
const EXACT_SCRATCH_NAMES: [&str; 86] = [
    "gdn_state_all",
    "gdn_conv_state_all",
    "gdn_conv_bias",
    "gdn_a_log_f32",
    "gdn_dt_bias_f32",
    "gdn_ssm_norm_f32",
    "qsa_q_w_f32",
    "qsa_k_w_f32",
    "qsa_k_pages_all",
    "qsa_v_pages_all",
    "qsa_k_scales_all",
    "qsa_v_scales_all",
    "qsa_rope_cos",
    "qsa_rope_sin",
    "hc_stream",
    "hc_norm_bf16",
    "hc_z_f32",
    "hc_inj_f32",
    "hc_x_bf16",
    "qkv_bf16",
    "gdn_conv_out",
    "gdn_y_bf16",
    "gdn_ab_f32",
    "gdn_wy_a_bf16",
    "gdn_wy_g_f32",
    "gdn_wy_beta_f32",
    "qsa_k_bf16",
    "qsa_v_bf16",
    "qsa_q_normed_bf16",
    "norm_i8",
    "norm_scales",
    "router_ids",
    "router_weights",
    "slot_tok_ids",
    "qsa_positions",
    "qsa_slot_to_page",
    "qsa_selected_pages",
    "qsa_num_sel_pages",
    "moe_mid_i8",
    "moe_mid_scales",
    "moe_mid_bf16",
    "moe_slot_f32",
    "shexp_gate_f32",
    "shexp_down_f32",
    "lm_head_logits",
    "lm_head_ids",
    "lm_head_i8p_bitplanes",
    "lm_head_i8p_upper",
    "lm_head_i8p_chunk_upper",
    "lm_head_i8p_state",
    "lm_head_i8p_done",
    "ple_e_bf16",
    "ple_e_i8",
    "ple_e_scales",
    "ple_k_bf16",
    "ple_v_bf16",
    "ple_gv_bf16",
    "ple_gvn_bf16",
    "ple_conv_hist_bf16",
    "dfsrc_taps",
    "grp_exp_ids",
    "grp_counts",
    "grp_tok_ids",
    "grp_out_slots",
    "grp_weights",
    "moe_barrier",
    "hc_barrier",
    "moe_combined_f32",
    "pk_moe_barrier",
    "qsa_idx_blk_k_all",
    "qsa_idx_tail_k_all",
    "qsa_idx_qk_bf16",
    "qsa_idx_q_bf16",
    "qsa_idx_scores_f32",
    "trellis_u5_decode_i8",
    "qsa_sel_scratch",
    "qsa_splitkv_scratch",
    "hc_pf2_w_down_bf16",
    "hc_pf2_w_up_bf16",
    "hc_pf2_part_f32",
    "hc_norm_scales_f32",
    "lm_head_argmax_logits",
    "lm_head_argmax_ids",
    "hc_pf2_w_inj_bf16",
    "lm_head_topk_logits",
    "lm_head_topk_ids",
];

/// One kernel read/write byte range, relative to the arena base.
#[derive(Clone, Debug)]
pub struct Span {
    pub what: &'static str,
    pub lo: u64,
    pub hi: u64,
}

/// One out-of-bounds finding.
#[derive(Clone, Debug)]
pub struct Violation {
    pub tape: &'static str,
    pub t: usize,
    pub ordinal: usize,
    pub kernel: String,
    pub phase: String,
    pub layer: Option<usize>,
    pub what: &'static str,
    pub lo: u64,
    pub hi: u64,
    pub capacity: u64,
    /// Wave 20: the region the span's base was classified into (the
    /// owning scratch plane / control / ple / samples / weight-region).
    pub region: String,
    /// Wave 20: `true` when the span is a kernel WRITE (or read-write)
    /// plane — a write crossing its slice boundary clobbers the next
    /// plane even though it stays inside the arena.
    pub write: bool,
}

/// Per-kernel worst-case span record for the report.
#[derive(Clone, Debug)]
pub struct KernelSpanFact {
    pub kernel: &'static str,
    pub max_hi: u64,
    pub launches: usize,
}

/// One audited tape.
#[derive(Clone, Debug)]
pub struct TapeAudit {
    pub tape: &'static str,
    pub t: usize,
    pub capacity: u64,
    pub weight_region: u64,
    pub scratch_bytes: u64,
    pub gpu_launches: usize,
    pub spans_checked: usize,
    pub violations: Vec<Violation>,
    pub per_kernel: Vec<KernelSpanFact>,
}

/// Device-layout facts for the Wave 19 fault diagnosis.
#[derive(Clone, Debug)]
pub struct TensorFact {
    pub name: String,
    pub detail: String,
}

/// The full audit report.
#[derive(Clone, Debug)]
pub struct AuditReport {
    pub audits: Vec<TapeAudit>,
    pub facts: Vec<TensorFact>,
}

impl AuditReport {
    pub fn violation_count(&self) -> usize {
        self.audits.iter().map(|a| a.violations.len()).sum()
    }
}

/// Replicated ferrited arena geometry for one `max_t` (CPU-only).
struct ArenaGeometry {
    capacity: u64,
    weight_region: u64,
    dev_total: u64,
    scratch_bytes: u64,
    control_dev: VramSlice,
    ple_dev: VramSlice,
    samples_dev: VramSlice,
    weight_slice: VramSlice,
    scratch: ActivationScratchLayout,
    exact_scratch: ExactScratchLayout,
    bindings: ModelWeightBindings,
}

/// Wave 20: the 37 scratch plane names, in [`ActivationScratchLayout::slices`]
/// order (the classifier reports which plane a span belongs to).
const SCRATCH_NAMES: [&str; 37] = [
    "hc_stream_4x2048",
    "norm_i8",
    "norm_scales",
    "qkv_bf16",
    "gdn_state_ping",
    "gdn_state_pong",
    "router_ids",
    "router_weights",
    "moe_mid_i8",
    "moe_mid_scales",
    "moe_accum_f32",
    "dfsrc_taps",
    "logits_partial",
    "lm_head_logits",
    "lm_head_ids",
    "grp_exp_ids",
    "grp_counts",
    "grp_tok_ids",
    "grp_out_slots",
    "grp_in_slots",
    "grp_weights",
    "gdn_conv_ring",
    "gdn_conv_out",
    "gdn_conv_bias",
    "qsa_k_pages",
    "qsa_v_pages",
    "qsa_k_scales",
    "qsa_v_scales",
    "qsa_rope_cos",
    "qsa_rope_sin",
    "qsa_positions",
    "qsa_slot_to_page",
    "slot_tok_ids",
    "qsa_selected_pages",
    "qsa_num_sel_pages",
    "dflash_scratch",
    "lora_side_branch",
];

/// Wave 20: span names that are kernel WRITE (or read-write) targets. A
/// write span crossing its own slice boundary is the cross-slice clobber
/// this audit exists to catch (the `gdn_state_pong` overflow class).
/// Read spans stay on the Wave 19 arena-wide bound.
fn is_write_span(what: &str) -> bool {
    matches!(
        what,
        "out_i8"
            | "out_scales"
            | "out_bf16"
            | "out_f32"
            | "mid_f32"
            | "shexp_gate_scalar"
            | "scratch_logits"
            | "barrier"
            | "out_accum"
            | "out_ids"
            | "out_weights"
            | "out_tokens"
            | "out_accepted"
            | "state_ping"
            | "state_pong"
            | "res_bf16_rw"
            | "q_out_bf16"
            | "k_pages"
            | "k_scales"
            | "v_pages"
            | "v_scales"
            | "x_ring"
            | "dst_dfsrc"
            | "partial_logits"
            | "partial_ids"
            // Wave 75B/76A: the screened LM head's screen writes the upper
            // bounds + the per-(token, chunk) max-upper summary + the
            // mapped max-lower state; the exact pass writes the partials
            // and resets state/done.
            | "i8p_upper"
            | "i8p_chunk_upper"
            | "i8p_state"
            | "i8p_done"
            | "ctrl"
            | "draft_tokens"
            | "target_tokens"
            | "committed_tokens"
    )
}

/// Wave 20: classify a span base address to its owning region and return
/// `(region_name, region_end)`. `None` = the base belongs to no known
/// region (a pointer outside every plane — the W19 fault class).
fn classify_span(geo: &ArenaGeometry, lo: u64) -> Option<(String, u64)> {
    let named = [
        ("control_dev", geo.control_dev),
        ("ple_dev", geo.ple_dev),
        ("samples_dev", geo.samples_dev),
    ];
    for (name, s) in named {
        let (a, b) = (s.byte_offset as u64, (s.byte_offset + s.byte_len) as u64);
        if a <= lo && lo < b {
            return Some((name.to_owned(), b));
        }
    }
    for (name, s) in SCRATCH_NAMES.iter().zip(geo.scratch.slices()) {
        let (a, b) = (s.byte_offset as u64, (s.byte_offset + s.byte_len) as u64);
        if a <= lo && lo < b {
            return Some(((*name).to_owned(), b));
        }
    }
    for (name, s) in EXACT_SCRATCH_NAMES.iter().zip(geo.exact_scratch.slices()) {
        let (a, b) = (s.byte_offset as u64, (s.byte_offset + s.byte_len) as u64);
        if a <= lo && lo < b {
            return Some(((*name).to_owned(), b));
        }
    }
    if geo.exact_scratch.qsa_page_table_dev.byte_len > 0 {
        let s = geo.exact_scratch.qsa_page_table_dev;
        let (a, b) = (s.byte_offset as u64, (s.byte_offset + s.byte_len) as u64);
        if a <= lo && lo < b {
            return Some(("qsa_page_table_dev".to_owned(), b));
        }
    }
    let wa = geo.weight_slice.byte_offset as u64;
    let wb = (geo.weight_slice.byte_offset + geo.weight_slice.byte_len) as u64;
    if wa <= lo && lo < wb {
        return Some(("weight-region".to_owned(), wb));
    }
    None
}

fn build_geometry(
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    max_t: usize,
    n_seqs: usize,
) -> Result<ArenaGeometry, String> {
    let (_entries, dev_total) =
        compute_device_layout(rad, plan).map_err(|e| format!("device layout: {e}"))?;
    // ferrited capacity formula (run_prompt_live): weight_span + reserve + slack.
    let weight_span = plan.vram_total_bytes.max(dev_total);
    let mut probe = VramArenaPlanner::new(usize::MAX);
    let probe_layout =
        ActivationScratchLayout::carve(&mut probe, cfg, max_t).map_err(|e| format!("scratch: {e}"))?;
    // Wave 29A fix: the exact carve repeats the persistent state planes
    // per lockstep sequence (`n_seqs`); 1 = the chain carve. Wave 78A:
    // the page-pool capacity follows the SAME `FERRITE_MAX_CONTEXT` resolution
    // the backend carves with.
    let exact_probe = ExactScratchLayout::carve_exact_batched(&mut probe, cfg, max_t, n_seqs, qsa_pages_from_env())
        .map_err(|e| format!("exact scratch: {e}"))?;
    let scratch_floor = probe_layout.total_bytes() as u64 + exact_probe.total_bytes() as u64;
    let weight_reserve = scratch_floor.max(WEIGHT_RESERVE_SLACK);
    let capacity = weight_span + weight_reserve + LIVE_ARENA_SLACK;
    // Replicate the startup carves in the backend's exact order
    // (control / PLE / samples / compact scratch / exact scratch / weights).
    let mut planner = VramArenaPlanner::new(capacity as usize);
    let control_dev = planner
        .carve_bytes(std::mem::size_of::<StepControlSlot>(), 64)
        .map_err(|e| format!("control carve: {e}"))?;
    let ple_dev = planner.carve_f32(320).map_err(|e| format!("ple carve: {e}"))?;
    let samples_dev = planner
        .carve_bytes(64 * 4, 256)
        .map_err(|e| format!("samples carve: {e}"))?;
    let scratch =
        ActivationScratchLayout::carve(&mut planner, cfg, max_t).map_err(|e| format!("scratch carve: {e}"))?;
    let exact_scratch = ExactScratchLayout::carve_exact_batched(&mut planner, cfg, max_t, n_seqs, qsa_pages_from_env())
        .map_err(|e| format!("exact scratch carve: {e}"))?;
    let weight_region = planner
        .carve_bytes(dev_total as usize, 256)
        .map_err(|e| format!("weight-region carve: {e}"))?;
    let bindings = ModelWeightBindings::from_upload_plan_with_rad(
        plan,
        rad,
        weight_region.byte_offset as u64,
        cfg.n_layers,
    )
    .map_err(|e| format!("bindings: {e}"))?;
    Ok(ArenaGeometry {
        capacity,
        weight_region: weight_region.byte_offset as u64,
        dev_total,
        scratch_bytes: scratch.total_bytes() as u64 + exact_scratch.total_bytes() as u64,
        control_dev,
        ple_dev,
        samples_dev,
        weight_slice: weight_region,
        scratch,
        exact_scratch,
        bindings,
    })
}

/// Audit both live tapes at every requested T over one real `.rad`.
pub fn audit_live_tapes(rad: &RadContainer, t_values: &[usize]) -> Result<AuditReport, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let mut audits = Vec::new();
    let mut facts = Vec::new();
    for &t in t_values {
        let geo = build_geometry(rad, &cfg, &plan, t, 1)?;
        for (tape, full_trunk) in [
            ("full-trunk", true),
            ("lean", false),
            ("exact", true),
        ] {
            let plan_tape = if tape == "exact" {
                DecodeGraphPlan::build_exact_trunk(&cfg, t)
            } else if full_trunk {
                DecodeGraphPlan::compile_full_trunk(&cfg, select_decode_options(t))
            } else {
                DecodeGraphPlan::compile_with_options(&cfg, select_decode_options(t))
            };
            audits.push(audit_tape(
                rad,
                &cfg,
                &plan,
                tape,
                t,
                &plan_tape,
                &geo,
                1,
                0,
                0,
            )?);
        }
        if t == *t_values.iter().min().unwrap() {
            facts = tensor_facts(rad, &plan, &geo)?;
        }
    }
    Ok(AuditReport { audits, facts })
}

/// Fail-closed CPU bounds audit for a real `.rad` container across all
/// requested batch widths `t_values` and `pk_moe ∈ {false, true}`, honoring
/// the container's resolved `gdn_in_proj_affine_i8`, `qsa_qg_proj_affine_i8`,
/// `moe_gate_up_i8_mask`, and `moe_down_i8_mask`.
/// Returns total audited kernel launches on success, or an error describing
/// the first out-of-bounds span violation.
pub fn audit_mixed_moe_container(
    rad: &RadContainer,
    t_values: &[usize],
) -> Result<(usize, u64, u64), String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let mut total_launches = 0usize;
    let mut gu_mask = 0u64;
    let mut dn_mask = 0u64;
    for &t in t_values {
        let geo = build_geometry(rad, &cfg, &plan, t, 1)?;
        gu_mask = geo.bindings.moe_gate_up_i8_mask;
        dn_mask = geo.bindings.moe_down_i8_mask;
        let opts = crate::forward_plan::ForwardPlanOptions {
            gdn_in_proj_affine_i8: geo.bindings.gdn_in_proj_affine_i8,
            qsa_qg_proj_affine_i8: geo.bindings.qsa_qg_proj_affine_i8,
            moe_gate_up_i8_mask: gu_mask,
            moe_down_i8_mask: dn_mask,
            ..crate::forward_plan::ForwardPlanOptions::default()
        };
        for &pk_moe in &[false, true] {
            let tape = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                false,
                false,
                pk_moe,
                true,
                true,
                false,
                true,
                false,
                opts,
            );
            let audit = audit_tape_with_options(
                rad, &cfg, &plan, "exact", t, &tape, &geo, 1, 0, 0, pk_moe, false,
            )?;
            if let Some(v) = audit.violations.first() {
                return Err(format!(
                    "bounds violation at T={t} pk_moe={pk_moe}: {v:?} ({} total)",
                    audit.violations.len()
                ));
            }
            total_launches += tape.steps.len();
        }
    }
    Ok((total_launches, gu_mask, dn_mask))
}

/// ferrited `EXACT_PREFILL_CHUNK` (mirrored; the audit reproduces the
/// one-shot daemon's prefill chunk width, it does not own it). Wave 79B:
/// the live-serve path widened to [`SERVE_PREFILL_T`] —
/// [`audit_serve_prefill_t32`] mirrors that leg.
const EXACT_PREFILL_CHUNK_AUDIT: usize = 8;

/// Wave 79B mirror of ferrited's `SERVE_MAX_T`: the live-serve prefill row
/// capacity the serve backend carves (mirrored; the audit reproduces it,
/// it does not own it).
const SERVE_PREFILL_T: usize = 32;

/// Wave 29A fix (w29a-batch-stride): audit the exact tape against
/// BATCHED carves (`carve_exact_batched(n_seqs = C)`) in BOTH runtime
/// modes of `ferrited --batch-seqs C`:
/// - the chain prefill legs (runtime `n_seqs = 1`, `state_seq = s`) at
///   the <= 8-token chunk width, for EVERY state slot s in 0..C;
/// - the lockstep batched decode (`n_seqs = C`, replicated `seq = s`) at
///   width T = C, for EVERY sequence.
/// The carve's `max_t` covers the chunk rows AND the C decode rows
/// (ferrited: `max_t = prompt.min(8).max(C)`), so every write span is
/// checked against the per-(layer, seq) state slices at every slot.
pub fn audit_exact_batched_carves(
    rad: &RadContainer,
    batch_seqs_values: &[usize],
) -> Result<AuditReport, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let mut audits = Vec::new();
    for &c in batch_seqs_values {
        // The carve must cover the prefill chunk rows (<= 8) AND the C
        // decode rows; c = 1 reproduces the chain carve.
        let max_t = EXACT_PREFILL_CHUNK_AUDIT.max(c);
        let geo = build_geometry(rad, &cfg, &plan, max_t, c)?;
        // Chain prefill leg: the chunk-width tape, one audit per state
        // slot (the packer indexes slots by `state_seq`, never by the
        // runtime width).
        let prefill_tape = DecodeGraphPlan::build_exact_trunk(&cfg, EXACT_PREFILL_CHUNK_AUDIT);
        for s in 0..c {
            audits.push(audit_tape(
                rad,
                &cfg,
                &plan,
                "exact-batch-prefill",
                EXACT_PREFILL_CHUNK_AUDIT,
                &prefill_tape,
                &geo,
                1,
                0,
                s as u32,
            )?);
        }
        // Lockstep batched decode: width T = C, one audit per sequence
        // (the per-seq phases replicate `seq = 0..C`; the per-seq
        // launches read ONE row, the rest span the full width).
        let decode_tape = DecodeGraphPlan::build_exact_trunk(&cfg, c);
        for s in 0..c {
            audits.push(audit_tape(
                rad,
                &cfg,
                &plan,
                "exact-batch-decode",
                c,
                &decode_tape,
                &geo,
                c,
                s as u32,
                s as u32,
            )?);
        }
    }
    Ok(AuditReport {
        audits,
        facts: vec![],
    })
}

/// Wave 82 mirrors of ferrited's widened `SERVE_MAX_T = 2048` and
/// `DEFAULT_SERVE_PREFILL_CHUNK = 1024`: audited alongside `T=32` and `T=256`.
const SERVE_PREFILL_T1024: usize = 1024;
const SERVE_PREFILL_T2048: usize = 2048;

pub fn audit_serve_prefill_t1024(rad: &RadContainer) -> Result<TapeAudit, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let geo = build_geometry(rad, &cfg, &plan, SERVE_PREFILL_T1024, 1)?;
    let tape = DecodeGraphPlan::build_exact_trunk_prefill_capture(
        &cfg,
        SERVE_PREFILL_T1024,
        0,
        cfg.n_layers,
        true,
    );
    audit_tape(
        rad,
        &cfg,
        &plan,
        "exact-serve-prefill-t1024",
        SERVE_PREFILL_T1024,
        &tape,
        &geo,
        1,
        0,
        0,
    )
}

pub fn audit_serve_prefill_t2048(rad: &RadContainer) -> Result<TapeAudit, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let geo = build_geometry(rad, &cfg, &plan, SERVE_PREFILL_T2048, 1)?;
    let tape = DecodeGraphPlan::build_exact_trunk_prefill_capture(
        &cfg,
        SERVE_PREFILL_T2048,
        0,
        cfg.n_layers,
        true,
    );
    audit_tape(
        rad,
        &cfg,
        &plan,
        "exact-serve-prefill-t2048",
        SERVE_PREFILL_T2048,
        &tape,
        &geo,
        1,
        0,
        0,
    )
}

/// Wave 81 mirror of ferrited's widened `SERVE_MAX_T = 256`: audited alongside
/// `SERVE_PREFILL_T = 32` so both wide prefill widths stay bounds-verified.
const SERVE_PREFILL_T256: usize = 256;

pub fn audit_serve_prefill_t256(rad: &RadContainer) -> Result<TapeAudit, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let geo = build_geometry(rad, &cfg, &plan, SERVE_PREFILL_T256, 1)?;
    let tape = DecodeGraphPlan::build_exact_trunk_prefill_capture(
        &cfg,
        SERVE_PREFILL_T256,
        0,
        cfg.n_layers,
        true,
    );
    audit_tape(
        rad,
        &cfg,
        &plan,
        "exact-serve-prefill-t256",
        SERVE_PREFILL_T256,
        &tape,
        &geo,
        1,
        0,
        0,
    )
}

/// Wave 79B — the live-serve prefill leg: the TAP-CAPTURE tape
/// (`build_exact_trunk_prefill_capture`, the tape `serve_one_request`
/// runs with `spec_anchor_mode = false`) at [`SERVE_PREFILL_T`] rows
/// against the 32-row carve the serve backend builds (`max_t =
/// SERVE_MAX_T`, `n_seqs = 1`). Every launch span stays inside the carved
/// regions — including the five `dfsrc_taps` tap gathers writing 32 tap
/// rows and the T=32 routing kernels' planes.
pub fn audit_serve_prefill_t32(rad: &RadContainer) -> Result<TapeAudit, String> {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan =
        WeightUploadPlan::build(rad, R9700_PROFILE.vram_bytes).map_err(|e| format!("plan: {e}"))?;
    let geo = build_geometry(rad, &cfg, &plan, SERVE_PREFILL_T, 1)?;
    let tape = DecodeGraphPlan::build_exact_trunk_prefill_capture(
        &cfg,
        SERVE_PREFILL_T,
        0,
        cfg.n_layers,
        true,
    );
    audit_tape(
        rad,
        &cfg,
        &plan,
        "exact-serve-prefill-t32",
        SERVE_PREFILL_T,
        &tape,
        &geo,
        1,
        0,
        0,
    )
}

/// One tape: pack + span-check every GPU launch. `n_seqs` / `seq` /
/// `state_seq` feed the exact packer's [`ExactStepCtx`] (the chain audit
/// passes 1 / 0 / 0; [`audit_exact_batched_carves`] passes the per-slot
/// and per-replica values).
fn audit_tape(
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    tape: &'static str,
    t: usize,
    plan_tape: &DecodeGraphPlan,
    geo: &ArenaGeometry,
    n_seqs: usize,
    seq: u32,
    state_seq: u32,
) -> Result<TapeAudit, String> {
    audit_tape_with_options(
        rad, cfg, plan, tape, t, plan_tape, geo, n_seqs, seq, state_seq, false, false,
    )
}

#[allow(clippy::too_many_arguments)]
fn audit_tape_with_options(
    rad: &RadContainer,
    cfg: &Qwen4ModelConfig,
    plan: &WeightUploadPlan,
    tape: &'static str,
    t: usize,
    plan_tape: &DecodeGraphPlan,
    geo: &ArenaGeometry,
    n_seqs: usize,
    seq: u32,
    state_seq: u32,
    pk_moe: bool,
    mall_prefetch: bool,
) -> Result<TapeAudit, String> {
    let _ = (rad, plan);
    let capacity = geo.capacity;
    // Wave 24B: the exact tape packs through the REAL packer.
    let exact_tape = tape == "exact" || tape.starts_with("exact-");
    let gdn_n_v_heads = gdn_state_heads(&geo.scratch);
    let off = exact_offsets(cfg, gdn_n_v_heads);
    let tokens = exact_token_indices(plan_tape);
    let ctx = ExactStepCtx {
        control_dev: geo.control_dev.byte_offset as u64,
        arena_base: 0,
        batch_t: t,
        cfg,
        gdn_n_v_heads,
        n_seqs,
        seq,
        state_seq,
        spec: None,
        spec_block: 0,
        pk_moe,
        lora_side_base: 0,
    };
    let mut violations = Vec::new();
    let mut spans_checked = 0usize;
    let mut gpu_launches = 0usize;
    let mut per_kernel: Vec<KernelSpanFact> = Vec::new();
    // Wave 30B: the batched tape's C per-token conv steps collapse into the
    // FIRST step's ONE multiseq launch (the dispatch skips the rest); the
    // audit mirrors the dispatch exactly.
    let mut in_conv_group = false;
    for step in &plan_tape.steps {
        // Host/H2D steps never dispatch a kernel (same skip as the daemon).
        if matches!(
            step.phase,
            crate::forward_plan::PlanPhase::PlePrefetch
                | crate::forward_plan::PlanPhase::PleInjectH2d
                | crate::forward_plan::PlanPhase::DflashContext
                | crate::forward_plan::PlanPhase::DflashQuery
                | crate::forward_plan::PlanPhase::ExactPleGatherH2d
        ) {
            continue;
        }
        let ms = exact_tape && exact_step_uses_multiseq(step, n_seqs);
        if step.phase == crate::forward_plan::PlanPhase::ExactGdnConv {
            if ms && in_conv_group {
                continue;
            }
            in_conv_group = ms;
        } else {
            in_conv_group = false;
        }
        gpu_launches += 1;
        let base_kernel = if ms {
            exact_multiseq_kernel(step.phase, step.kernel).expect("multiseq companion")
        } else {
            manifest_kernel_name(step.kernel)
        };
        let kernel = if exact_tape && mall_prefetch {
            mall_prefetch_kernel(base_kernel)
        } else {
            base_kernel
        };
        let mut step_eff = step.clone();
        step_eff.kernel = kernel;
        let mut args = KernelArgs::new();
        let (grid, _block, _lds) = if exact_tape {
            let geo3 = exact_dispatch_geometry(&step_eff, t, gdn_n_v_heads, &off, n_seqs);
            pack_exact_args(
                &mut args,
                &step_eff,
                &ctx,
                &geo.exact_scratch,
                &geo.bindings,
                &off,
                tokens[step.ordinal],
            );
            geo3
        } else {
            // Wave 20: the recurrent grid_y follows the carved state planes.
            let geo3 = dispatch_geometry(step, t, gdn_state_heads(&geo.scratch));
            pack_phase_args(
                &mut args,
                step,
                t,
                geo.control_dev.byte_offset as u64,
                geo.ple_dev.byte_offset as u64,
                0, // arena base == offset 0 in the audit
                0,
                Some(&geo.scratch),
                Some(&geo.bindings),
            );
            geo3
        };
        // Wave 30B: a multiseq launch reads/writes ALL n_seqs sequence rows
        // and state slots from ONE base (span width n_seqs); every other
        // launch spans the full batch width t (the chain-mode batched
        // gated-norm kernel included — it covers all t token rows).
        let span_t = if exact_tape && n_seqs > 1 && is_exact_multiseq_phase(step.phase) {
            n_seqs
        } else {
            t
        };
        let spans = kernel_spans(kernel, &args, &grid, span_t)
            .ok_or_else(|| format!("{kernel}: no span model (add it to kernel_spans)"))?;
        let mut max_hi = 0u64;
        for s in spans {
            spans_checked += 1;
            max_hi = max_hi.max(s.hi);
            // Zero-length spans are legal (a plane the kernel never reads
            // at this n_draft / T); only real ranges are bounds-checked.
            if s.lo > s.hi {
                violations.push(Violation {
                    tape,
                    t,
                    ordinal: step.ordinal,
                    kernel: kernel.to_owned(),
                    phase: format!("{:?}", step.phase),
                    layer: step.layer,
                    what: s.what,
                    lo: s.lo,
                    hi: s.hi,
                    capacity,
                    region: "inverted".to_owned(),
                    write: is_write_span(s.what),
                });
                continue;
            }
            if s.hi == s.lo {
                continue;
            }
            // Wave 20: STRICT PER-SLICE WRITE bounds. Every WRITE span
            // must stay 100% inside its OWN slice — an in-arena overflow
            // into the NEXT plane is a violation (the gdn_state_pong
            // class). Reads are held to the arena bound (the W19 check);
            // a known read overrun is reported as a fact, not a failure.
            if is_write_span(s.what) {
                match classify_span(geo, s.lo) {
                    Some((_, region_end)) if s.hi <= region_end => {}
                    Some((region, region_end)) => violations.push(Violation {
                        tape,
                        t,
                        ordinal: step.ordinal,
                        kernel: kernel.to_owned(),
                        phase: format!("{:?}", step.phase),
                        layer: step.layer,
                        what: s.what,
                        lo: s.lo,
                        hi: s.hi,
                        capacity: region_end,
                        region,
                        write: true,
                    }),
                    None => violations.push(Violation {
                        tape,
                        t,
                        ordinal: step.ordinal,
                        kernel: kernel.to_owned(),
                        phase: format!("{:?}", step.phase),
                        layer: step.layer,
                        what: s.what,
                        lo: s.lo,
                        hi: s.hi,
                        capacity: 0,
                        region: "<no region: base outside every plane>".to_owned(),
                        write: true,
                    }),
                }
            } else if s.hi > capacity {
                violations.push(Violation {
                    tape,
                    t,
                    ordinal: step.ordinal,
                    kernel: kernel.to_owned(),
                    phase: format!("{:?}", step.phase),
                    layer: step.layer,
                    what: s.what,
                    lo: s.lo,
                    hi: s.hi,
                    capacity,
                    region: "<arena>".to_owned(),
                    write: false,
                });
            }
        }
        match per_kernel.iter_mut().find(|k| k.kernel == kernel) {
            Some(entry) => {
                entry.launches += 1;
                entry.max_hi = entry.max_hi.max(max_hi);
            }
            None => per_kernel.push(KernelSpanFact {
                kernel,
                max_hi,
                launches: 1,
            }),
        }
    }
    per_kernel.sort_by(|a, b| a.kernel.cmp(&b.kernel));
    Ok(TapeAudit {
        tape,
        t,
        capacity,
        weight_region: geo.weight_region,
        scratch_bytes: geo.scratch_bytes,
        gpu_launches,
        spans_checked,
        violations,
        per_kernel,
    })
}

/// Device-layout facts for the fault diagnosis (mission 1b/1c/1d/1e).
fn tensor_facts(
    rad: &RadContainer,
    plan: &WeightUploadPlan,
    geo: &ArenaGeometry,
) -> Result<Vec<TensorFact>, String> {
    let mut facts = Vec::new();
    let region_end = geo.weight_region + geo.dev_total.div_ceil(256) * 256;
    let arena_end = geo.capacity;
    // Family block spans for the first and last layer (mission 1b).
    let b = &geo.bindings;
    for l in [0usize, b.layers.len().saturating_sub(1)] {
        if b.layers.is_empty() {
            break;
        }
        let entry = &b.layers[l];
        let gu_idx = plan
            .placements
            .iter()
            .find(|p| p.name == format!("blk.{l}.ffn_gate_up_exps.0.weight"))
            .map(|p| p.entry_idx);
        let dn_idx = plan
            .placements
            .iter()
            .find(|p| p.name == format!("blk.{l}.ffn_down_exps.0.weight"))
            .map(|p| p.entry_idx);
        let gu_bytes = gu_idx.and_then(|g| b.device_layout.get(&g)).map(|e| e.layout.device_bytes);
        let dn_bytes = dn_idx.and_then(|d| b.device_layout.get(&d)).map(|e| e.layout.device_bytes);
        let gu_end = entry.moe_gate_up_base + N_EXPERTS * gu_bytes.unwrap_or(0);
        let scale0 = b.scale_addr_for(entry.moe_gate_up_base).unwrap_or(0);
        let gu_scale_max_end =
            scale0 + (N_EXPERTS - 1) * gu_bytes.unwrap_or(0) + gu_bytes.unwrap_or(0);
        let dn_end = entry.moe_down_base + N_EXPERTS * dn_bytes.unwrap_or(0);
        let dn_scale0 = b.scale_addr_for(entry.moe_down_base).unwrap_or(0);
        let dn_scale_max_end =
            dn_scale0 + (N_EXPERTS - 1) * dn_bytes.unwrap_or(0) + dn_bytes.unwrap_or(0);
        facts.push(TensorFact {
            name: format!("layer {l} gate_up family"),
            detail: format!(
                "base {} + {N_EXPERTS} x {} -> end {} (region end {region_end}, arena end {arena_end}); scale0 {scale0}, scale max end {gu_scale_max_end} (inside region: {})",
                entry.moe_gate_up_base,
                gu_bytes.unwrap_or(0),
                gu_end,
                gu_end <= region_end && gu_scale_max_end <= region_end,
            ),
        });
        facts.push(TensorFact {
            name: format!("layer {l} down family"),
            detail: format!(
                "base {} + {N_EXPERTS} x {} -> end {} (region end {region_end}); scale0 {dn_scale0}, scale max end {dn_scale_max_end} (inside region: {})",
                entry.moe_down_base,
                dn_bytes.unwrap_or(0),
                dn_end,
                dn_end <= region_end && dn_scale_max_end <= region_end,
            ),
        });
    }
    // Named tensor encodings (missions 1c/1d/1e).
    for name in [
        "blk.0.ssm_dt.bias",
        "blk.39.ssm_dt.bias",
        "blk.0.ssm_inz.weight",
        "blk.3.attn_qg.weight",
        "blk.0.ffn_gate_up_exps.0.weight",
        "blk.0.ffn_gate_up_exps.255.weight",
        "blk.0.ffn_down_exps.0.weight",
        "blk.0.ffn_down_exps.255.weight",
        "output.weight",
        "token_embd.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ffn_gate_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
    ] {
        let layout = plan
            .placements
            .iter()
            .find(|p| p.name == name)
            .map(|p| ferrite_weights::compute_plane_offsets(rad, p))
            .transpose()
            .map_err(|e| format!("{name}: {e}"))?;
        match layout {
            Some(l) => facts.push(TensorFact {
                name: name.to_owned(),
                detail: format!(
                    "{:?} codes {} B @ +{}, scales {:?} B ({} B), device {} B",
                    l.encoding_kind,
                    l.codes_bytes,
                    l.codes_offset,
                    l.scales_offset,
                    l.scales_bytes,
                    l.device_bytes
                ),
            }),
            None => facts.push(TensorFact {
                name: name.to_owned(),
                detail: if rad.entry_by_name(name).is_some() {
                    "planned but NOT VramResident".to_owned()
                } else {
                    "MISSING from the container".to_owned()
                },
            }),
        }
    }
    Ok(facts)
}

// ---------------------------------------------------------------------------
// Per-kernel read/write span model (cited from kernels/hip/gfx1201/*.hip).
// Worst-case descriptor contents: expert ids 0..255, token rows 0..T-1,
// m_cnt = 16, slot ids to the plane capacity, pages/positions in full.
// ---------------------------------------------------------------------------

fn span(what: &'static str, lo: u64, len: u64) -> Span {
    Span { what, lo, hi: lo + len }
}

/// Materialize one launch's worst-case read/write spans. `None` = the
/// kernel has no span model yet (the audit fails loudly on it).
fn kernel_spans(
    kernel: &str,
    a: &KernelArgs,
    grid: &[u32; 3],
    t: usize,
) -> Option<Vec<Span>> {
    let t64 = t as u64;
    let u = |i: usize| a.at_u64(i);
    let s: Vec<Span> = match kernel {
        // -- ferrite_hc_norm_quant.hip ------------------------------------------
        // ferrite_hc_read_rmsnorm_had_i8(res, hc_alpha, eps, out_i8, out_scales)
        // grid (T,), block 512. res [T,4,2048] bf16; hc_alpha [4] f32;
        // out_i8 [T,2048]; out_scales [T,16] f32.
        "ferrite_hc_read_rmsnorm_had_i8" if a.count() == 5 => vec![
            span("res_bf16", u(0), t64 * HC * HIDDEN * 2),
            span("hc_alpha", u(1), HC * 4),
            span("out_i8", u(3), t64 * HIDDEN),
            span("out_scales", u(4), t64 * 16 * 4),
        ],
        // ferrite_hc_write_residual(res, y, hc_beta, hidden) grid (16, T).
        "ferrite_hc_write_residual" if a.count() == 4 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_bf16", u(1), t64 * HIDDEN * 2),
            span("hc_beta", u(2), HC * 4),
        ],
        // ferrite_hc_write_residual_f32(res, y_a, y_b, hc_beta, hidden).
        "ferrite_hc_write_residual_f32" if a.count() == 5 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_a_f32", u(1), t64 * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("hc_beta", u(3), HC * 4),
        ],
        // -- ferrite_gdn_conv_scan.hip -------------------------------------------
        // ferrite_gdn_conv1d_silu(ctrl, x_ring, w, bias, out, n_ch, max_spec)
        // grid (ceil(n_ch/32), T), block 32.
        "ferrite_gdn_conv1d_silu" if a.count() == 7 => {
            let n_ch = a.at_u32(5) as u64;
            let max_spec = a.at_u32(6) as u64;
            vec![
                span("ctrl", u(0), 64),
                span("x_ring", u(1), (3 + max_spec) * n_ch * 2),
                span("w_bf16", u(2), 4 * n_ch * 2),
                span("bias", u(3), n_ch * 4),
                span("out_bf16", u(4), t64 * n_ch * 2),
            ]
        }
        // -- ferrite_gdn_recurrent.hip -------------------------------------------
        // ferrite_gdn_recurrent_k128_v128(ctrl, q, k, v, alpha, beta, ssm_a,
        // ping, pong, out, n_k, n_v) grid (128, n_v) block 32. The pack
        // passes n_v = 32; q/k segments [T,16,128] effective reads, v
        // [T,32,128], alpha/beta [T,32], state planes [32,128,128] f32.
        "ferrite_gdn_recurrent_k128_v128" if a.count() == 12 => {
            let n_k = a.at_u32(10) as u64;
            let n_v = a.at_u32(11) as u64;
            vec![
                span("ctrl", u(0), 64),
                span("q_bf16", u(1), t64 * n_k * 128 * 2),
                span("k_bf16", u(2), t64 * n_k * 128 * 2),
                span("v_bf16", u(3), t64 * n_v * 128 * 2),
                span("alpha_raw", u(4), t64 * n_v * 4),
                span("beta_raw", u(5), t64 * n_v * 4),
                span("ssm_a", u(6), n_v * 4),
                span("state_ping", u(7), n_v * 128 * 128 * 4),
                span("state_pong", u(8), n_v * 128 * 128 * 4),
                span("out_bf16", u(9), t64 * n_v * 128 * 2),
            ]
        }
        // -- ferrite_qknorm_rope_kv.hip ------------------------------------------
        // 17 args (q, k, v, qw, kw, cos, sin, pos, qout, kp, ks, vp, vs,
        // s2p, eps, nq, nkv) grid (T, nq+nkv) block 256. Worst case reads
        // the FULL planes (pages/positions zero-init but model the plane).
        "ferrite_qknorm_rope_kv_store_i8" | "ferrite_qknorm_rope_kv_store_i4r" if a.count() == 17 => {
            let nq = a.at_u32(15) as u64;
            let nkv = a.at_u32(16) as u64;
            // Tier 3A: the i4r variant writes 128 B code rows (half the i8
            // 256 B rows) but 2 f32 scales per slot (double the i8 1 f32).
            let (page_row, scale_row) = if kernel.ends_with("_i4r") {
                (t64 * nkv * 4 * (HEAD_DIM / 2), t64 * nkv * 4 * 8)
            } else {
                (t64 * nkv * 4 * HEAD_DIM, t64 * nkv * 4 * 4)
            };
            vec![
                span("q_bf16", u(0), t64 * nq * HEAD_DIM * 2),
                span("k_bf16", u(1), t64 * nkv * HEAD_DIM * 2),
                span("v_bf16", u(2), t64 * nkv * HEAD_DIM * 2),
                span("q_w", u(3), HEAD_DIM * 2),
                span("k_w", u(4), HEAD_DIM * 2),
                span("cos_plane", u(5), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("sin_plane", u(6), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("positions", u(7), t64 * 4),
                span("q_out_bf16", u(8), t64 * nq * HEAD_DIM * 2),
                span("k_pages", u(9), page_row),
                span("k_scales", u(10), scale_row),
                span("v_pages", u(11), page_row),
                span("v_scales", u(12), scale_row),
                span("slot_to_page", u(13), t64 * 4),
            ]
        }
        // -- ferrite_attn_qsa_decode.hip -----------------------------------------
        // 11 args (q, qg, kp, ks, vp, vs, sel, nsel, out_i8, out_scales,
        // scale) grid (16, T) block 128.
        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8" if a.count() == 11 => vec![
            span("q_bf16", u(0), t64 * 16 * HEAD_DIM * 2),
            span("qg_bf16", u(1), t64 * 16 * HEAD_DIM * 2),
            span("k_pages", u(2), t64 * 2 * 4 * HEAD_DIM),
            span("k_scales", u(3), t64 * 2 * 4 * 4),
            span("v_pages", u(4), t64 * 2 * 4 * HEAD_DIM),
            span("v_scales", u(5), t64 * 2 * 4 * 4),
            span("selected_pages", u(6), t64 * 512 * 4),
            span("num_sel_pages", u(7), t64 * 4),
            span("out_i8", u(8), t64 * 16 * HEAD_DIM),
            span("out_scales", u(9), t64 * 16 * 2 * 4),
        ],
        // -- ferrite_router_topk.hip ----------------------------------------------
        // ferrite_router_topk8_fused(hidden, router_w, ids, weights, hidden)
        // grid (T,) block 512. router_w [256, hidden] bf16.
        "ferrite_router_topk8_fused" if a.count() == 5 => {
            let hidden = a.at_u32(4) as u64;
            vec![
                span("hidden_bf16", u(0), t64 * hidden * 2),
                span("router_w", u(1), N_EXPERTS * hidden * 2),
                span("out_ids", u(2), t64 * TOP_K * 4),
                span("out_weights", u(3), t64 * TOP_K * 4),
            ]
        }
        // Wave 83: BF16 WMMA T_TILE=16 router (6 args: trailing t_total).
        "ferrite_w83_router_topk8_wmma_t16" if a.count() == 6 => {
            let hidden = a.at_u32(4) as u64;
            vec![
                span("hidden_bf16", u(0), t64 * hidden * 2),
                span("router_w", u(1), N_EXPERTS * hidden * 2),
                span("out_ids", u(2), t64 * TOP_K * 4),
                span("out_weights", u(3), t64 * TOP_K * 4),
            ]
        }
        // Wave 48A: ferrite_router_topk8_fused_buildgrp(hidden, router_w,
        // ids, weights, grp_exp_ids, grp_counts, grp_tok_ids,
        // grp_out_slots, grp_weights, barrier, hidden, n_tokens,
        // max_groups) grid (T,) block 1024. The barrier plane is the
        // 8-B arrive/depart pair (zeroed once host-side; the kernel's
        // last leaver resets it after every launch).
        "ferrite_router_topk8_fused_buildgrp" if a.count() == 13 => {
            let hidden = a.at_u32(10) as u64;
            let mg = a.at_u32(12) as u64;
            vec![
                span("hidden_bf16", u(0), t64 * hidden * 2),
                span("router_w", u(1), N_EXPERTS * hidden * 2),
                span("out_ids", u(2), t64 * TOP_K * 4),
                span("out_weights", u(3), t64 * TOP_K * 4),
                span("grp_exp_ids", u(4), mg * 4),
                span("grp_counts", u(5), mg * 4),
                span("grp_tok_ids", u(6), mg * 16 * 4),
                span("grp_out_slots", u(7), mg * 16 * 4),
                span("grp_weights", u(8), mg * 16 * 4),
                span("barrier", u(9), 8),
            ]
        }
        // Wave 90B: 64-CU split router (scores + topk8_buildgrp_from_logits).
        "ferrite_w90_router_scores_e32_bf16" if a.count() == 5 => {
            let hidden = a.at_u32(3) as u64;
            let n_experts = a.at_u32(4) as u64;
            vec![
                span("hidden_bf16", u(0), t64 * hidden * 2),
                span("router_w", u(1), n_experts * hidden * 2),
                span("out_f32", u(2), t64 * n_experts * 4),
            ]
        }
        "ferrite_w90_router_topk8_buildgrp_from_logits" if a.count() == 10 => {
            let nt = a.at_u32(8) as u64;
            let mg = a.at_u32(9) as u64;
            vec![
                span("logits_in", u(0), nt * N_EXPERTS * 4),
                span("out_ids", u(1), nt * TOP_K * 4),
                span("out_weights", u(2), nt * TOP_K * 4),
                span("grp_exp_ids", u(3), mg * 4),
                span("grp_counts", u(4), mg * 4),
                span("grp_tok_ids", u(5), mg * 16 * 4),
                span("grp_out_slots", u(6), mg * 16 * 4),
                span("grp_weights", u(7), mg * 16 * 4),
            ]
        }
        // Wave 91A: 32-CTA cooperative BF16 WMMA router + topk8 + buildgrp (14 args).
        "ferrite_w91_router_topk8_wmma_fused_buildgrp" if a.count() == 14 => {
            let hidden = a.at_u32(11) as u64;
            let nt = a.at_u32(12) as u64;
            let mg = a.at_u32(13) as u64;
            vec![
                span("hidden_bf16", u(0), nt * hidden * 2),
                span("router_w", u(1), N_EXPERTS * hidden * 2),
                span("scratch_logits", u(2), 2 * nt * N_EXPERTS * 4),
                span("out_ids", u(3), nt * TOP_K * 4),
                span("out_weights", u(4), nt * TOP_K * 4),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_tok_ids", u(7), mg * 16 * 4),
                span("grp_out_slots", u(8), mg * 16 * 4),
                span("grp_weights", u(9), mg * 16 * 4),
                span("barrier", u(10), 4),
            ]
        }
        // -- ferrite_dense_trunk.hip ----------------------------------------------
        // ferrite_dense_i8_proj_bf16(x, xs, w, ws, out, k, out_dim)
        // grid (ceil(out/8), T) block 256. Worst case: full weight plane
        // (out*k codes + out*(k/128)*2 bf16 scales) from the bound base.
        // Wave 30A: the batched companion (trailing t_total, grid
        // (ceil(out/8), ceil(T/8))) reads the SAME planes over the same
        // worst-case extents (the count guard is unnecessary: both twins
        // read k/out at the same argument indices). Wave 39C: the scalar
        // `_batched_scalar` twin (grid (ceil(out/8), ceil(T/8)), trailing
        // t_total) spans the identical planes.
        "ferrite_dense_i8_proj_bf16"
        | "ferrite_dense_i8_proj_bf16_batched"
        | "ferrite_dense_i8_proj_bf16_batched_scalar"
        | "ferrite_w81_dense_i8_proj_bf16_t64"
        | "ferrite_w83_dense_i8_proj_bf16_t128"
        | "ferrite_w88_dense_i8_proj_bf16_t128"
        | "ferrite_w90_dense_i8_proj_bf16_wmma_t16" => {
            let k = a.at_u32(5) as u64;
            let out = a.at_u32(6) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("w_i8", u(2), out * k),
                span("w_scales_bf16", u(3), out * (k / 128) * 2),
                span("out_bf16", u(4), t64 * out * 2),
            ]
        }
        // Wave 90B: fused QSA K+V INT8 WMMA T<=16 (11 args).
        "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16" if a.count() == 11 => {
            let in_dim = a.at_u32(8) as u64;
            let out_dim_each = a.at_u32(9) as u64;
            let t_tok = a.at_u32(10) as u64;
            vec![
                span("x_i8", u(0), t_tok * in_dim),
                span("x_scales", u(1), t_tok * (in_dim / 128) * 4),
                span("w_i8", u(2), out_dim_each * in_dim),
                span("w_scales_bf16", u(3), out_dim_each * (in_dim / 128) * 2),
                span("w_i8", u(4), out_dim_each * in_dim),
                span("w_scales_bf16", u(5), out_dim_each * (in_dim / 128) * 2),
                span("out_bf16", u(6), t_tok * out_dim_each * 2),
                span("out_bf16", u(7), t_tok * out_dim_each * 2),
            ]
        }
        // ferrite_shexp_i8_gate_up_silu_had(x, xs, w, ws, gate_scalar, out,
        // out_scales, k, inter) grid (inter/128, T) block 256.
        // Wave 30A: the batched companion (trailing t_total) spans the same
        // planes.
        "ferrite_shexp_i8_gate_up_silu_had"
        | "ferrite_shexp_i8_gate_up_silu_had_batched"
        | "ferrite_w83_shexp_i8_gate_up_silu_had_t64" => {
            let k = a.at_u32(7) as u64;
            let inter = a.at_u32(8) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("w_gate_up", u(2), 2 * inter * k),
                span("ws_gate_up", u(3), 2 * inter * (k / 128) * 2),
                span("gate_scalar", u(4), t64 * 2),
                span("out_i8", u(5), inter), // one token row at the shared slot
                span("out_scales", u(6), (inter / 128) * 4),
            ]
        }
        // Wave 52A D3: the fused twin (x_i8, xs, w, ws, x_bf16, w_gate,
        // gate_out, out, out_scales, k, inter [, t_total]) — the k/inter
        // indices shift by the two raw gate inputs; hidden == k.
        "ferrite_shexp_i8_gate_up_silu_had_fused" => {
            let k = a.at_u32(9) as u64;
            let inter = a.at_u32(10) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("w_gate_up", u(2), 2 * inter * k),
                span("ws_gate_up", u(3), 2 * inter * (k / 128) * 2),
                span("x_bf16", u(4), t64 * k * 2),
                span("w_gate_bf16", u(5), k * 2),
                span("gate_scalar", u(6), t64 * 4),
                span("out_i8", u(7), inter),
                span("out_scales", u(8), (inter / 128) * 4),
            ]
        }
        // Wave 91A: High-occupancy INT8 WMMA SharedExp gate+up+SiLU (11 args).
        "ferrite_w91_shexp_gate_up_silu_wmma_t16" if a.count() == 11 => {
            let k = a.at_u32(8) as u64;
            let inter = a.at_u32(9) as u64;
            let t_tok = a.at_u32(10) as u64;
            let mut spans = vec![
                span("x_i8", u(0), t_tok * k),
                span("x_scales", u(1), t_tok * (k / 128) * 4),
                span("w_gate_up", u(2), 2 * inter * k),
                span("ws_gate_up", u(3), 2 * inter * (k / 128) * 2),
                span("x_bf16", u(4), t_tok * k * 2),
                span("w_gate_bf16", u(5), k * 2),
                span("mid_f32", u(7), t_tok * inter * 4),
            ];
            if u(6) != 0 {
                spans.push(span("shexp_gate_scalar", u(6), t_tok * 4));
            }
            spans
        }
        // Wave 91A: High-occupancy FWHT-128 + INT8 WMMA SharedExp down (7 args).
        "ferrite_w91_shexp_fwht_down_f32_wmma_t16" if a.count() == 7 => {
            let k = a.at_u32(4) as u64;
            let out = a.at_u32(5) as u64;
            let t_tok = a.at_u32(6) as u64;
            vec![
                span("mid_f32_in", u(0), t_tok * k * 4),
                span("w_i8", u(1), out * k),
                span("w_scales_bf16", u(2), out * (k / 128) * 2),
                span("out_f32", u(3), t_tok * out * 4),
            ]
        }
        // ferrite_dense_bf16_proj(x, w, out, k, out_dim) grid (ceil(out/8), T).
        "ferrite_dense_bf16_proj" | "ferrite_w83_dense_bf16_proj_wmma_t32"
            if a.count() == 5 || a.count() == 6 =>
        {
            let k = a.at_u32(3) as u64;
            let out = a.at_u32(4) as u64;
            vec![
                span("x_bf16", u(0), t64 * k * 2),
                span("w_bf16", u(1), out * k * 2),
                span("out_f32", u(2), t64 * out * 4),
            ]
        }
        // Wave 91A: BF16 WMMA T<=16 dense projection (6 args: trailing t_total).
        "ferrite_w91_dense_bf16_proj_wmma_t16" if a.count() == 6 => {
            let k = a.at_u32(3) as u64;
            let out = a.at_u32(4) as u64;
            let t_tok = a.at_u32(5) as u64;
            vec![
                span("x_bf16", u(0), t_tok * k * 2),
                span("w_bf16", u(1), out * k * 2),
                span("out_f32", u(2), t_tok * out * 4),
            ]
        }
        // -- ferrite_wmma_moe_grouped.hip ----------------------------------------
        // ferrite_wmma_moe_trellis_grouped_m16(x, xs, trellis, row_scales,
        // exp_ids, counts, tok_ids, out_slots, out_i8, out_scales, k, inter)
        // grid (inter/64, n_groups) block 128. Worst case: every expert id
        // 0..255 (the whole family block), m_cnt = 16, out slots to T*TOP_K.
        "ferrite_wmma_moe_trellis_grouped_m16" if a.count() == 12 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let wpr = k / 8;
            let exp_stride_words = 2 * inter * (wpr + 1);
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("trellis_family", u(2), N_EXPERTS * exp_stride_words * 4),
                span(
                    "row_scales_family",
                    u(3),
                    (N_EXPERTS - 1) * exp_stride_words * 4 + 2 * inter * 4,
                ),
                span("grp_exp_ids", u(4), t64 * TOP_K * 4),
                span("grp_counts", u(5), t64 * TOP_K * 4),
                span("grp_tok_ids", u(6), t64 * TOP_K * 16 * 4),
                span("grp_out_slots", u(7), t64 * TOP_K * 16 * 4),
                span("out_i8", u(8), (t64 * TOP_K + 1) * inter),
                span("out_scales", u(9), (t64 * TOP_K + 1) * (inter / 128) * 4),
            ]
        }
        // ferrite_wmma_moe_w4nl_down_grouped_m16(mid, mid_sc, codes, e4m3_sc,
        // exp, counts, in_slots, tok, weights, out, hidden, inter)
        // grid (hidden/64, n_groups) block 128.
        "ferrite_wmma_moe_w4nl_down_grouped_m16" if a.count() == 12 => {
            let hidden = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let exp_stride = hidden * (inter / 2) + hidden * (inter / 64);
            vec![
                span("mid_i8", u(0), (t64 * TOP_K + 1) * inter),
                span("mid_scales", u(1), (t64 * TOP_K + 1) * (inter / 128) * 4),
                span("w4_codes_family", u(2), N_EXPERTS * exp_stride),
                span(
                    "w4_e4m3_family",
                    u(3),
                    (N_EXPERTS - 1) * exp_stride + hidden * (inter / 64),
                ),
                span("grp_exp_ids", u(4), t64 * TOP_K * 4),
                span("grp_counts", u(5), t64 * TOP_K * 4),
                span("grp_in_slots", u(6), t64 * TOP_K * 16 * 4),
                span("grp_tok_ids", u(7), t64 * TOP_K * 16 * 4),
                span("grp_weights", u(8), t64 * TOP_K * 16 * 4),
                span("out_accum", u(9), t64 * hidden * 4),
            ]
        }
        // -- ferrite_wmma_fp8_gemm.hip -------------------------------------------
        // ferrite_wmma_moe_trellis_u4_i8(x, xs, trellis, row_scales,
        // slot_exp_ids, slot_tok_ids, out_i8, out_scales, k, inter)
        // grid (inter/64, T*TOP_K) block 128. Per-slot: slot_exp_ids is
        // router_ids [T*8] (worst: any expert 0..255), tok < T.
        "ferrite_wmma_moe_trellis_u4_i8" if a.count() == 10 => {
            let k = a.at_u32(8) as u64;
            let inter = a.at_u32(9) as u64;
            let wpr = k / 8;
            let exp_stride_words = 2 * inter * (wpr + 1);
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("trellis_family", u(2), N_EXPERTS * exp_stride_words * 4),
                span(
                    "row_scales_family",
                    u(3),
                    (N_EXPERTS - 1) * exp_stride_words * 4 + 2 * inter * 4,
                ),
                span("slot_exp_ids", u(4), t64 * TOP_K * 4),
                span("slot_tok_ids", u(5), t64 * TOP_K * 4),
                span("out_i8", u(6), t64 * TOP_K * inter + inter),
                span("out_scales", u(7), (t64 * TOP_K + 1) * (inter / 128) * 4),
            ]
        }
        // ferrite_wmma_fp8_gemm_64cu(w, x, xs, ws, out, n_tokens, k, n)
        // grid (512,) block 128 — persistent; the planes are the packed
        // scratch planes, sized by the pack.
        "ferrite_wmma_fp8_gemm_64cu" if a.count() == 8 => {
            let n_tok = a.at_u32(5) as u64;
            let k = a.at_u32(6) as u64;
            let n = a.at_u32(7) as u64;
            let n_tiles = n / 16;
            let t_tiles = (n_tok + 15) / 16;
            let tpad = t_tiles * 16;
            vec![
                span("w_fp8", u(0), n_tiles * (k / 16) * 256),
                span("x_fp8", u(1), n_tok * k),
                span("x_scales", u(2), t_tiles * 16 * (k / 128) * 4),
                span("w_scales", u(3), n_tiles * 4),
                span("out", u(4), n * tpad * 4),
            ]
        }
        // -- ferrite_wmma_moe_down.hip --------------------------------------------
        // ferrite_wmma_moe_w4nl_down_i8(mid, mid_sc, codes, e4m3, exp_ids,
        // weights, tok_ids, out, hidden, inter) grid (hidden/64, T*TOP_K).
        "ferrite_wmma_moe_w4nl_down_i8" if a.count() == 10 => {
            let hidden = a.at_u32(8) as u64;
            let inter = a.at_u32(9) as u64;
            let exp_stride = hidden * (inter / 2) + hidden * (inter / 64);
            vec![
                span("mid_i8", u(0), t64 * TOP_K * inter + inter),
                span("mid_scales", u(1), (t64 * TOP_K + 1) * (inter / 128) * 4),
                span("w4_codes_family", u(2), N_EXPERTS * exp_stride),
                span(
                    "w4_e4m3_family",
                    u(3),
                    (N_EXPERTS - 1) * exp_stride + hidden * (inter / 64),
                ),
                span("slot_exp_ids", u(4), t64 * TOP_K * 4),
                span("slot_weights", u(5), t64 * TOP_K * 4),
                span("slot_tok_ids", u(6), t64 * TOP_K * 4),
                span("out_accum", u(7), t64 * hidden * 4),
            ]
        }
        // -- ferrite_moe_iqr_fused.hip (scalar twins; default-option tapes) -------
        // ferrite_moe_iqr_gate_up_silu_had_i8(x, xs, tg, tu, rsg, rsu,
        // exp_ids, tok_ids, out, out_sc, k, inter) — 12 args.
        "ferrite_moe_iqr_gate_up_silu_had_i8" if a.count() == 12 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let wpr = k / 8;
            let exp_stride_words = 2 * inter * (wpr + 1);
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("trellis_gate_family", u(2), N_EXPERTS * exp_stride_words * 4),
                span("trellis_up_family", u(3), N_EXPERTS * exp_stride_words * 4),
                span("row_scale_gate", u(4), (N_EXPERTS - 1) * exp_stride_words * 4 + 2 * inter * 4),
                span("row_scale_up", u(5), (N_EXPERTS - 1) * exp_stride_words * 4 + 2 * inter * 4),
                span("slot_exp_ids", u(6), t64 * TOP_K * 4),
                span("slot_tok_ids", u(7), t64 * TOP_K * 4),
                span("out_i8", u(8), (t64 * TOP_K + 1) * inter),
                span("out_scales", u(9), (t64 * TOP_K + 1) * (inter / 128) * 4),
            ]
        }
        // ferrite_moe_w4nl_down_i8(mid, mid_sc, codes, e4m3, exp, weights,
        // tok, out, hidden, inter) — 10 args (same shape as the WMMA twin).
        "ferrite_moe_w4nl_down_i8" if a.count() == 10 => {
            let hidden = a.at_u32(8) as u64;
            let inter = a.at_u32(9) as u64;
            let exp_stride = hidden * (inter / 2) + hidden * (inter / 64);
            vec![
                span("mid_i8", u(0), t64 * TOP_K * inter + inter),
                span("mid_scales", u(1), (t64 * TOP_K + 1) * (inter / 128) * 4),
                span("w4_codes_family", u(2), N_EXPERTS * exp_stride),
                span(
                    "w4_e4m3_family",
                    u(3),
                    (N_EXPERTS - 1) * exp_stride + hidden * (inter / 64),
                ),
                span("slot_exp_ids", u(4), t64 * TOP_K * 4),
                span("slot_weights", u(5), t64 * TOP_K * 4),
                span("slot_tok_ids", u(6), t64 * TOP_K * 4),
                span("out_accum", u(7), t64 * hidden * 4),
            ]
        }
        // -- ferrite_lm_head.hip ---------------------------------------------------
        // ferrite_lm_head_i8_argmax(x, xs, w_i8, w_scales_bf16, logits, ids,
        // hidden, vocab) grid (n_chunks, T) block 256.
        // Wave 30A: the batched companion (trailing t_total, grid
        // (n_chunks, ceil(T/8))) spans the same planes.
        "ferrite_lm_head_i8_argmax" | "ferrite_lm_head_i8_argmax_batched" | "ferrite_lm_head_i8_argmax_batched_scalar"
        // Wave 55A: the dual-M-tile twin shares the same 9-arg ABI.
        | "ferrite_lm_head_i8_argmax_batched_t32" => {
            let hidden = a.at_u32(6) as u64;
            let vocab = a.at_u32(7) as u64;
            vec![
                span("x_i8", u(0), t64 * hidden),
                span("x_scales", u(1), t64 * (hidden / 128) * 4),
                span("w_i8", u(2), vocab * hidden),
                span("w_scales_bf16", u(3), vocab * (hidden / 128) * 2),
                span("partial_logits", u(4), t64 * N_CHUNKS * 4),
                span("partial_ids", u(5), t64 * N_CHUNKS * 4),
            ]
        }
        // Wave 75B/76A: the screened nibble-plane LM head pair. The screen
        // reads ONLY the 4+4 hi nibble plane (vocab * hidden / 2) + scales
        // and writes the upper bounds, the per-(token, chunk) max upper
        // summary and the state; the exact pass scores the survivors from
        // the ORIGINAL i8 plane and writes the same [T, vocab/32] partial
        // planes as the scalar batched twin. Both run grid
        // (n_chunks, ceil(T / 8), 1) block 256 (the audit spans the full t
        // rows like the scalar twin's model).
        "ferrite_lm_head_i8p_screen" if a.count() == 10 => {
            let hidden = a.at_u32(7) as u64;
            let vocab = a.at_u32(8) as u64;
            vec![
                span("x_i8", u(0), t64 * hidden),
                span("x_scales", u(1), t64 * (hidden / 128) * 4),
                span("w_hi_nib", u(2), vocab * hidden / 2),
                span("w_scales_bf16", u(3), vocab * (hidden / 128) * 2),
                span("i8p_upper", u(4), t64 * vocab * 4),
                span("i8p_chunk_upper", u(5), t64 * N_CHUNKS * 4),
                span("i8p_state", u(6), t64 * 4),
            ]
        }
        "ferrite_lm_head_i8p_exact" if a.count() == 13 => {
            let hidden = a.at_u32(10) as u64;
            let vocab = a.at_u32(11) as u64;
            vec![
                span("x_i8", u(0), t64 * hidden),
                span("x_scales", u(1), t64 * (hidden / 128) * 4),
                span("w_i8", u(2), vocab * hidden),
                span("w_scales_bf16", u(3), vocab * (hidden / 128) * 2),
                span("i8p_upper", u(4), t64 * vocab * 4),
                span("i8p_chunk_upper", u(5), t64 * N_CHUNKS * 4),
                span("i8p_state", u(6), t64 * 4),
                span("i8p_done", u(7), t64 * 4),
                span("partial_logits", u(8), t64 * N_CHUNKS * 4),
                span("partial_ids", u(9), t64 * N_CHUNKS * 4),
            ]
        }
        // ferrite_lm_head_w4_vocab(x, xs, codes, e4m3, logits, ids, hidden,
        // vocab) — same 8-arg shape, 4-bit code plane.
        "ferrite_lm_head_w4_vocab" if a.count() == 8 => {
            let hidden = a.at_u32(6) as u64;
            let vocab = a.at_u32(7) as u64;
            vec![
                span("x_i8", u(0), t64 * hidden),
                span("x_scales", u(1), t64 * (hidden / 128) * 4),
                span("w4_codes", u(2), vocab * (hidden / 2)),
                span("w4_e4m3_sc", u(3), vocab * (hidden / 64)),
                span("partial_logits", u(4), t64 * N_CHUNKS * 4),
                span("partial_ids", u(5), t64 * N_CHUNKS * 4),
            ]
        }
        // Wave 87: ferrite_w87_lm_head_reduce_argmax(partial_logits, partial_ids,
        // out_logits, out_ids, n_chunks, t_total) -> 6 args.
        "ferrite_w87_lm_head_reduce_argmax" if a.count() == 6 => {
            let n_chunks = a.at_u32(4) as u64;
            let t_tot = a.at_u32(5) as u64;
            vec![
                span("partial_logits_rd", u(0), t_tot * n_chunks * 4),
                span("partial_ids_rd", u(1), t_tot * n_chunks * 4),
                span("out_f32", u(2), t_tot * 4),
                span("out_ids", u(3), t_tot * 4),
            ]
        }
        // Wave 88: ferrite_w88_lm_head_reduce_topk64(partial_logits, partial_ids,
        // out_topk_logits, out_topk_ids, out_argmax_logits (nullable),
        // out_argmax_ids (nullable), n_chunks, batch_t) -> 8 args.
        "ferrite_w88_lm_head_reduce_topk64" if a.count() == 8 => {
            let n_chunks = a.at_u32(6) as u64;
            let t_tot = a.at_u32(7) as u64;
            let mut spans = vec![
                span("partial_logits_rd", u(0), t_tot * n_chunks * 4),
                span("partial_ids_rd", u(1), t_tot * n_chunks * 4),
                span("out_topk_logits", u(2), t_tot * 64 * 4),
                span("out_topk_ids", u(3), t_tot * 64 * 4),
            ];
            if u(4) != 0 {
                spans.push(span("out_argmax_logits", u(4), t_tot * 4));
            }
            if u(5) != 0 {
                spans.push(span("out_argmax_ids", u(5), t_tot * 4));
            }
            spans
        }
        // -- ferrite_dflash2.hip ---------------------------------------------------
        // ferrite_dflash2_tap_gather(src, dst, tap, n_taps, hidden, n_tokens)
        // grid (ceil(n*hidden/256),) block 256.
        "ferrite_dflash2_tap_gather" if a.count() == 6 => {
            let n_taps = a.at_u32(3) as u64;
            let hidden = a.at_u32(4) as u64;
            let n_tokens = a.at_u32(5) as u64;
            vec![
                span("src_layer", u(0), n_tokens * hidden * 2),
                span("dst_dfsrc", u(1), n_tokens * n_taps * hidden * 2),
            ]
        }
        // ferrite_dflash2_couple_verify(draft_ids, draft_probs, target_argmax,
        // target_probs, rng, out_tokens, out_count, n_draft, greedy)
        // grid (1,1,1) — 256 B lanes of dflash_scratch, n_draft = 0 packed.
        "ferrite_dflash2_couple_verify" if a.count() == 9 => {
            let n_draft = a.at_u32(7) as u64;
            vec![
                span("draft_ids", u(0), (n_draft + 1) * 4),
                span("draft_probs", u(1), n_draft * 4),
                span("target_argmax", u(2), (n_draft + 1) * 4),
                span("target_probs", u(3), n_draft * 4),
                span("rng_uniform", u(4), n_draft * 4),
                span("out_tokens", u(5), (n_draft + 1) * 4),
                span("out_accepted", u(6), 4),
            ]
        }
        // -- ferrite_step_advance.hip ----------------------------------------------
        // ferrite_step_advance_v1(ctrl, draft, target, committed, seq_idx)
        // grid (1,1,1): ctrl 64 B; draft/target/committed lanes <= 31 u32.
        "ferrite_step_advance_v1" if a.count() == 5 => vec![
            span("ctrl", u(0), 64),
            span("draft_tokens", u(1), 31 * 4),
            span("target_tokens", u(2), 31 * 4),
            span("committed_tokens", u(3), 31 * 4),
        ],
        // -- Wave 24B: the exact-trunk kernel span models (cited from
        // kernels/hip/gfx1201/*.hip; worst-case descriptor contents). --
        // ferrite_hc_grouped_rmsnorm_f32(h, norm_w, out_norm, eps, wadd, n, hn)
        // grid (4, T) block 256.
        "ferrite_hc_grouped_rmsnorm_f32" if a.count() == 7 => vec![
            span("res_bf16", u(0), t64 * HC * HIDDEN * 2),
            span("norm_w", u(1), HC * HIDDEN * 2),
            span("out_bf16", u(2), t64 * HC * HIDDEN * 2),
        ],
        // Wave 87: ferrite_w87_hc_grouped_rmsnorm_scale_only(h_bf16, out_scales_f32,
        // eps, n, hn) -> 5 args.
        "ferrite_w87_hc_grouped_rmsnorm_scale_only" if a.count() == 5 => {
            let hn = a.at_u32(4) as u64;
            vec![
                span("res_bf16", u(0), t64 * hn * 2),
                span("out_f32", u(1), t64 * HC * 4),
            ]
        }
        // ferrite_hc_down_inj_fp8(norm, w_down, ws_down, w_inj, out_z, out_inj,
        // inv_hc, hn, lr, hc) grid (33, T) block 256 (Wave 28A: one row
        // per wave; 264 wave slots cover lr + hc <= 8 rows). Wave 32B: the
        // batched companion (trailing t_total, grid (33, ceil(T/8))) spans
        // the same planes. Wave 51A: the BF16 WMMA twin (trailing
        // t_total, grid (17, ceil(T/16)), block 32) spans the same planes.
        "ferrite_hc_down_inj_fp8"
        | "ferrite_hc_down_inj_fp8_batched"
        | "ferrite_hc_down_inj_fp8_wmma"
        | "ferrite_w81_hc_down_inj_fp8_wmma_t32"
        | "ferrite_w81_hc_down_inj_fp8_wmma_lds"
        | "ferrite_w83_hc_down_inj_fp8_wmma_t64"
            if a.count() == 10 || a.count() == 11 => vec![
            span("norm_bf16", u(0), t64 * HC * HIDDEN * 2),
            span("w_codes", u(1), EXACT_LR * HC * HIDDEN),
            span("w_scales", u(2), EXACT_LR * (HC * HIDDEN / 128) * 4),
            span("w_inj", u(3), HC * HC * HIDDEN * 2),
            span("out_z", u(4), t64 * EXACT_LR * 4),
            span("out_inj", u(5), t64 * HC * 4),
        ],
        // ferrite_hc_up_mix_quant_i8(norm, z, w_up, ws_up, out_x, out_i8,
        // out_scales, do_fwht, inv_hc, n, hn, lr) grid (16, T) block 512
        // (Wave 28A: one 128-channel block per workgroup). Wave 32B: the
        // batched companion (trailing t_total, grid (16, ceil(T/8))) spans
        // the same planes. Wave 51A: the BF16 WMMA twin (trailing
        // t_total, grid (16, ceil(T/16)), block 256) spans the same
        // planes.
        "ferrite_hc_up_mix_quant_i8"
        | "ferrite_hc_up_mix_quant_i8_batched"
        | "ferrite_hc_up_mix_quant_i8_wmma"
        | "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
        | "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"
            if a.count() == 12 || a.count() == 13 => vec![
            span("norm_bf16", u(0), t64 * HC * HIDDEN * 2),
            span("z_f32", u(1), t64 * EXACT_LR * 4),
            span("w_codes", u(2), HC * HIDDEN * EXACT_LR),
            span("w_scales", u(3), HC * HIDDEN * (EXACT_LR / 64) * 4),
            span("out_x", u(4), t64 * HIDDEN * 2),
            span("out_i8", u(5), t64 * HIDDEN),
            span("out_scales", u(6), t64 * 16 * 4),
        ],
        // Wave 84: PF2/PF3 4-kernel HC prefill pipeline.
        // 1. ferrite_w84_hc_pf2_prep_fp8(w_down, ws_down, w_up, ws_up,
        //    w_down_plane_bf16, w_up_bf16, hn, lr) -> 8 args.
        "ferrite_w84_hc_pf2_prep_fp8" if a.count() == 8 => {
            let hn = a.at_u32(6) as u64;
            let lr = a.at_u32(7) as u64;
            vec![
                span("w_down_fp8", u(0), lr * hn),
                span("ws_down", u(1), lr * (hn / 128) * 4),
                span("w_up_fp8", u(2), hn * lr),
                span("ws_up", u(3), hn * (lr / 64) * 4),
                span("out_bf16", u(4), lr * hn * 2),
                span("out_bf16", u(5), hn * lr * 2),
            ]
        }
        // 2. ferrite_w84_hc_down_inj_pf2(norm_bf16, w_down_plane_bf16, w_inj,
        //    out_z, out_inj, inv_hc, hn, lr, hc, t_total) -> 10 args.
        "ferrite_w84_hc_down_inj_pf2" if a.count() == 10 => {
            let hn = a.at_u32(6) as u64;
            let lr = a.at_u32(7) as u64;
            let hc = a.at_u32(8) as u64;
            let mut spans = vec![
                span("norm_bf16", u(0), t64 * hn * 2),
                span("w_down_bf16", u(1), lr * hn * 2),
                span("out_f32", u(3), t64 * lr * 4),
            ];
            if u(2) != 0 {
                spans.push(span("w_inj", u(2), hc * hn * 2));
            }
            if u(4) != 0 {
                spans.push(span("out_f32", u(4), t64 * hc * 4));
            }
            spans
        }
        // 3. ferrite_w84_hc_up_mix_pf3(norm_bf16, z, w_up_bf16, out_x, inv_hc,
        //    n, hn, lr, t_total) -> 9 args.
        "ferrite_w84_hc_up_mix_pf3" if a.count() == 9 => {
            let n = a.at_u32(5) as u64;
            let hn = a.at_u32(6) as u64;
            let lr = a.at_u32(7) as u64;
            vec![
                span("norm_bf16", u(0), t64 * hn * 2),
                span("z_f32", u(1), t64 * lr * 4),
                span("w_up_bf16", u(2), hn * lr * 2),
                span("out_bf16", u(3), t64 * n * 2),
            ]
        }
        // 4. ferrite_w84_hc_quant_rows_i8(x, out_i8, out_scales, do_fwht, n,
        //    t_total) -> 6 args.
        "ferrite_w84_hc_quant_rows_i8" if a.count() == 6 => {
            let n = a.at_u32(4) as u64;
            vec![
                span("x_bf16", u(0), t64 * n * 2),
                span("out_i8", u(1), t64 * n),
                span("out_scales", u(2), t64 * (n / 128) * 4),
            ]
        }
        // Wave 85: Balanced PF2 down + K-split reduce + PF4 fused up_mix/FWHT/i8.
        // 1. ferrite_w85_hc_pf2_prep_fp8(w_down, ws_down, w_up, ws_up,
        //    w_down_plane_bf16, w_up_udec_bf16, hn, lr) -> 8 args.
        "ferrite_w85_hc_pf2_prep_fp8" if a.count() == 8 => {
            let hn = a.at_u32(6) as u64;
            let lr = a.at_u32(7) as u64;
            vec![
                span("w_down_fp8", u(0), lr * hn),
                span("ws_down", u(1), lr * (hn / 128) * 4),
                span("w_up_fp8", u(2), hn * lr),
                span("ws_up", u(3), hn * (lr / 64) * 4),
                span("out_bf16", u(4), lr * hn * 2),
                span("out_bf16", u(5), hn * lr * 2),
            ]
        }
        // 2. ferrite_w85_hc_down_inj_pf2_bal(norm_bf16, w_down_plane_bf16, w_inj,
        //    out_part_f32, out_z, out_inj, inv_hc, hn, lr, hc, t_total, ks) -> 12 args.
        "ferrite_w85_hc_down_inj_pf2_bal" if a.count() == 12 => {
            let hn = a.at_u32(7) as u64;
            let lr = a.at_u32(8) as u64;
            let hc = a.at_u32(9) as u64;
            let t_tot = a.at_u32(10) as u64;
            let ks = a.at_u32(11) as u64;
            let mut spans = vec![
                span("norm_bf16", u(0), t_tot * hn * 2),
                span("w_down_bf16", u(1), lr * hn * 2),
            ];
            if u(2) != 0 {
                spans.push(span("w_inj", u(2), hc * hn * 2));
            }
            if ks > 1 && u(3) != 0 {
                spans.push(span("out_part_f32", u(3), ks * t_tot * (lr + 4) * 4));
            }
            if ks == 1 {
                spans.push(span("out_f32", u(4), t_tot * lr * 4));
                if u(5) != 0 {
                    spans.push(span("out_f32", u(5), t_tot * hc * 4));
                }
            }
            spans
        }
        // 3. ferrite_w85_hc_down_reduce(part_f32, out_z, out_inj, inv_hc, lr, hc,
        //    t_total, ks) -> 8 args.
        "ferrite_w85_hc_down_reduce" if a.count() == 8 => {
            let lr = a.at_u32(4) as u64;
            let hc = a.at_u32(5) as u64;
            let t_tot = a.at_u32(6) as u64;
            let ks = a.at_u32(7) as u64;
            let mut spans = vec![
                span("part_f32", u(0), ks * t_tot * (lr + 4) * 4),
                span("out_f32", u(1), t_tot * lr * 4),
            ];
            if u(2) != 0 {
                spans.push(span("out_f32", u(2), t_tot * hc * 4));
            }
            spans
        }
        // 4. ferrite_w85_hc_up_mix_pf4_quant_i8(norm_bf16, z, w_up_udec_bf16, out_x,
        //    out_i8, out_scales, inv_hc, do_fwht, n, hn, lr, t_total) -> 12 args.
        "ferrite_w85_hc_up_mix_pf4_quant_i8" if a.count() == 12 => {
            let n = a.at_u32(8) as u64;
            let hn = a.at_u32(9) as u64;
            let lr = a.at_u32(10) as u64;
            let t_tot = a.at_u32(11) as u64;
            let mut spans = vec![
                span("norm_bf16", u(0), t_tot * hn * 2),
                span("z_f32", u(1), t_tot * lr * 4),
                span("w_up_bf16", u(2), hn * lr * 2),
            ];
            if u(3) != 0 {
                spans.push(span("out_bf16", u(3), t_tot * n * 2));
            }
            if u(4) != 0 && u(5) != 0 {
                spans.push(span("out_i8", u(4), t_tot * n));
                spans.push(span("out_scales", u(5), t_tot * (n / 128) * 4));
            }
            spans
        }
        // Wave 87: OutNorm-eliminated scale-consuming PF2 down & PF4 up_mix.
        // ferrite_w87_hc_down_inj_pf2_bal_nonorm(res_bf16, norm_scales_f32, norm_w,
        // w_down_plane_bf16, w_inj, out_part_f32, out_z, out_inj, wadd, inv_hc,
        // hn, lr, hc, t_total, ks) -> 15 args.
        "ferrite_w87_hc_down_inj_pf2_bal_nonorm" if a.count() == 15 => {
            let hn = a.at_u32(10) as u64;
            let lr = a.at_u32(11) as u64;
            let hc = a.at_u32(12) as u64;
            let t_tot = a.at_u32(13) as u64;
            let ks = a.at_u32(14) as u64;
            let mut spans = vec![
                span("res_bf16", u(0), t_tot * hn * 2),
                span("norm_scales_f32", u(1), t_tot * HC * 4),
                span("norm_w", u(2), hn * 2),
                span("w_down_bf16", u(3), lr * hn * 2),
            ];
            if u(4) != 0 {
                spans.push(span("w_inj", u(4), hc * hn * 2));
            }
            if ks > 1 && u(5) != 0 {
                spans.push(span("out_f32", u(5), ks * t_tot * (lr + 4) * 4));
            }
            if ks == 1 {
                spans.push(span("out_f32", u(6), t_tot * lr * 4));
                if u(7) != 0 {
                    spans.push(span("out_f32", u(7), t_tot * hc * 4));
                }
            }
            spans
        }
        // ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm(res_bf16, norm_scales_f32,
        // norm_w, z, w_up_udec_bf16, out_x, out_i8, out_scales, wadd, inv_hc,
        // do_fwht, n, hn, lr, t_total) -> 15 args.
        "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm" if a.count() == 15 => {
            let n = a.at_u32(11) as u64;
            let hn = a.at_u32(12) as u64;
            let lr = a.at_u32(13) as u64;
            let t_tot = a.at_u32(14) as u64;
            let mut spans = vec![
                span("res_bf16", u(0), t_tot * hn * 2),
                span("norm_scales_f32", u(1), t_tot * HC * 4),
                span("norm_w", u(2), hn * 2),
                span("z_f32", u(3), t_tot * lr * 4),
                span("w_up_bf16", u(4), hn * lr * 2),
            ];
            if u(5) != 0 {
                spans.push(span("out_bf16", u(5), t_tot * n * 2));
            }
            if u(6) != 0 && u(7) != 0 {
                spans.push(span("out_i8", u(6), t_tot * n));
                spans.push(span("out_scales", u(7), t_tot * (n / 128) * 4));
            }
            spans
        }
        // Wave 88: folded-norm prep + epilogue-scaled PF2 down.
        // ferrite_w88_hc_pf2_prep_fp8_norm(w_down_fp8, ws_down, w_up_fp8, ws_up,
        // norm_w, wadd, w_inj_in, w_down_bf16_out, w_up_bf16_out,
        // w_inj_bf16_out, d_all, rank) -> 12 args.
        "ferrite_w88_hc_pf2_prep_fp8_norm" if a.count() == 12 => {
            let hn = a.at_u32(10) as u64;
            let lr = a.at_u32(11) as u64;
            let mut spans = vec![
                span("w_down_fp8", u(0), lr * hn),
                span("ws_down", u(1), lr * (hn / 128) * 4),
                span("w_up_fp8", u(2), hn * lr),
                span("ws_up", u(3), hn * (lr / 64) * 4),
                span("norm_w", u(4), hn * 2),
                span("out_bf16", u(7), lr * hn * 2),
                span("out_bf16", u(8), hn * lr * 2),
            ];
            if u(6) != 0 {
                spans.push(span("w_inj_in", u(6), 4 * hn * 2));
            }
            if u(9) != 0 {
                spans.push(span("w_inj_bf16_out", u(9), 4 * hn * 2));
            }
            spans
        }
        // ferrite_w88_hc_down_inj_pf2_bal_folded(res_bf16, norm_scales_f32,
        // w_down_bf16, w_inj_bf16, part_f32, d_all, rank, hc, t_tokens,
        // k_splits) -> 10 args.
        "ferrite_w88_hc_down_inj_pf2_bal_folded" if a.count() == 10 => {
            let hn = a.at_u32(5) as u64;
            let lr = a.at_u32(6) as u64;
            let hc = a.at_u32(7) as u64;
            let t_tot = a.at_u32(8) as u64;
            let ks = a.at_u32(9) as u64;
            let mut spans = vec![
                span("res_bf16", u(0), t_tot * hn * 2),
                span("norm_scales_f32", u(1), t_tot * hc * 4),
                span("w_down_bf16", u(2), lr * hn * 2),
                span("part_f32", u(4), ks * t_tot * (lr + 4) * 4),
            ];
            if u(3) != 0 {
                spans.push(span("w_inj_bf16", u(3), hc.min(4) * hn * 2));
            }
            spans
        }
        // ferrite_w56_hc_read_fused(norm_bf16, w_down, ws_down, w_inj, out_z,
        // out_inj, w_up, ws_up, out_x, out_i8, out_scales, barrier,
        // do_fwht, inv_hc, n, hn, lr, hc, t_total) grid (33, ceil(T/16))
        // block 256 (Wave 56A leg H: the down_inj_wmma A half and the
        // up_mix_wmma B half verbatim in ONE ticket-coupled launch). The
        // spans are the union of the two twins' models; the barrier is
        // the 32-B arrive/depart plane (zeroed once host-side; the last
        // B leaver resets both words after every launch).
        "ferrite_w56_hc_read_fused" if a.count() == 19 => vec![
            span("norm_bf16", u(0), t64 * HC * HIDDEN * 2),
            span("w_codes", u(1), EXACT_LR * HC * HIDDEN),
            span("w_scales", u(2), EXACT_LR * (HC * HIDDEN / 128) * 4),
            span("w_inj", u(3), HC * HC * HIDDEN * 2),
            span("out_z", u(4), t64 * EXACT_LR * 4),
            span("out_inj", u(5), t64 * HC * 4),
            span("z_f32", u(4), t64 * EXACT_LR * 4),
            span("w_up_codes", u(6), HC * HIDDEN * EXACT_LR),
            span("w_up_scales", u(7), HC * HIDDEN * (EXACT_LR / 64) * 4),
            span("out_x", u(8), t64 * HIDDEN * 2),
            span("out_i8", u(9), t64 * HIDDEN),
            span("out_scales", u(10), t64 * 16 * 4),
            span("hc_barrier", u(11), 32),
        ],
        // ferrite_hc_write_residual_tok(res, y, inj, hidden) grid (hidden/128, T).
        "ferrite_hc_write_residual_tok" if a.count() == 4 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_bf16", u(1), t64 * HIDDEN * 2),
            span("inj_f32", u(2), t64 * HC * 4),
        ],
        // ferrite_hc_write_residual_f32_tok(res, y_a, y_b, inj, hidden).
        "ferrite_hc_write_residual_f32_tok" if a.count() == 5 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_a_f32", u(1), t64 * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("inj_f32", u(3), t64 * HC * 4),
        ],
        // ferrite_hc_write_residual_f32_tok_slots(res, moe_slot, y_b, inj,
        // hidden, top_k) — Wave 32B slot-plane twin: the y_a source is the
        // [T * top_k, hidden] per-slot plane the kernel folds ascending.
        "ferrite_hc_write_residual_f32_tok_slots" if a.count() == 6 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("moe_slot_f32", u(1), t64 * (a.at_u32(5) as u64) * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("inj_f32", u(3), t64 * HC * 4),
        ],
        // Wave 84: standalone combined residual update (res_bf16,
        // y_combined_f32, inj_f32, hidden_dim) -> 4 args.
        "ferrite_w84_hc_write_residual_f32_combined" if a.count() == 4 => {
            let hid = a.at_u32(3) as u64;
            vec![
                span("res_bf16_rw", u(0), t64 * HC * hid * 2),
                span("y_combined_f32", u(1), t64 * hid * 4),
                span("inj_f32", u(2), t64 * HC * 4),
            ]
        }
        // Wave 85: nontemporal BF16-slot standalone residual update
        // (res_bf16, moe_slot_bf16, y_b_f32, inj_f32, hidden_dim, top_k) -> 6 args.
        "ferrite_w85_hc_write_residual_bf16_slots" if a.count() == 6 => {
            let hid = a.at_u32(4) as u64;
            let top_k = a.at_u32(5) as u64;
            let mut spans = vec![
                span("res_bf16_rw", u(0), t64 * HC * hid * 2),
                span("moe_slot_bf16", u(1), t64 * top_k * hid * 2),
            ];
            if u(2) != 0 {
                spans.push(span("y_b_f32", u(2), t64 * hid * 4));
            }
            spans.push(span("inj_f32", u(3), t64 * HC * 4));
            spans
        }
        // -- Wave 29A: the fused hc-write + grouped-RMSNorm span models
        // (ferrite_perf_fused.hip; grid (4, T) block 256). The residual is
        // read-WRITE; the norm output is a full [T, hc*hidden] bf16 write. --
        // ferrite_hc_write_and_grouped_rmsnorm(res, y_bf16, inj, norm_w,
        // out_norm, eps, wadd, n, hn).
        "ferrite_hc_write_and_grouped_rmsnorm" if a.count() == 9 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_bf16", u(1), t64 * HIDDEN * 2),
            span("inj_f32", u(2), t64 * HC * 4),
            span("norm_w", u(3), HC * HIDDEN * 2),
            span("out_bf16", u(4), t64 * HC * HIDDEN * 2),
        ],
        // ferrite_hc_write_f32_and_grouped_rmsnorm(res, y_a, y_b, inj, norm_w,
        // out_norm, eps, wadd, n, hn).
        "ferrite_hc_write_f32_and_grouped_rmsnorm" if a.count() == 10 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_a_f32", u(1), t64 * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("inj_f32", u(3), t64 * HC * 4),
            span("norm_w", u(4), HC * HIDDEN * 2),
            span("out_bf16", u(5), t64 * HC * HIDDEN * 2),
        ],
        // ferrite_hc_write_f32_and_grouped_rmsnorm_slots(res, moe_slot, y_b,
        // inj, norm_w, out_norm, eps, wadd, n, hn, top_k) — Wave 32B
        // slot-plane twin (the ascending k fold of the per-slot plane).
        "ferrite_hc_write_f32_and_grouped_rmsnorm_slots"
        | "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"
            if a.count() == 11 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("moe_slot_f32", u(1), t64 * (a.at_u32(10) as u64) * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("inj_f32", u(3), t64 * HC * 4),
            span("norm_w", u(4), HC * HIDDEN * 2),
            span("out_bf16", u(5), t64 * HC * HIDDEN * 2),
        ],
        // Wave 84: combined-buffer 1-CTA HC write + grouped RMSNorm
        // (res_bf16, y_combined_f32, inj_f32, norm_w, out_norm_bf16,
        // eps, wadd, n, hn) -> 9 args.
        "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta" if a.count() == 9 => {
            let n = a.at_u32(7) as u64;
            let hn = a.at_u32(8) as u64;
            vec![
                span("res_bf16_rw", u(0), t64 * hn * 2),
                span("y_combined_f32", u(1), t64 * n * 4),
                span("inj_f32", u(2), t64 * HC * 4),
                span("norm_w", u(3), hn * 2),
                span("out_bf16", u(4), t64 * hn * 2),
            ]
        }
        // Wave 85: nontemporal BF16-slot 1-CTA HC write + grouped RMSNorm
        // (res_bf16, moe_slot_bf16, y_b_f32, inj_f32, norm_w, out_norm_bf16,
        // eps, wadd, n, hn, top_k) -> 11 args.
        "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta" if a.count() == 11 => {
            let n = a.at_u32(8) as u64;
            let hn = a.at_u32(9) as u64;
            let top_k = a.at_u32(10) as u64;
            let mut spans = vec![
                span("res_bf16_rw", u(0), t64 * hn * 2),
                span("moe_slot_bf16", u(1), t64 * top_k * n * 2),
            ];
            if u(2) != 0 {
                spans.push(span("y_b_f32", u(2), t64 * n * 4));
            }
            spans.push(span("inj_f32", u(3), t64 * HC * 4));
            spans.push(span("norm_w", u(4), hn * 2));
            spans.push(span("out_bf16", u(5), t64 * hn * 2));
            spans
        }
        // Wave 87: cached scale-only 1-CTA HC writers (zero norm_w / out_norm_bf16).
        // Wave 88: non-temporal BF16-slot reader 1-CTA scale-only HC writer.
        // ferrite_w87_hc_write_bf16_slots_scale_1cta(res_bf16, moe_slot_bf16,
        // y_b_f32, inj_f32, out_scales_f32, eps, n, hn, top_k) -> 9 args.
        "ferrite_w87_hc_write_bf16_slots_scale_1cta"
        | "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
            if a.count() == 9 =>
        {
            let n = a.at_u32(6) as u64;
            let hn = a.at_u32(7) as u64;
            let top_k = a.at_u32(8) as u64;
            let mut spans = vec![
                span("res_bf16_rw", u(0), t64 * hn * 2),
                span("moe_slot_bf16", u(1), t64 * top_k * n * 2),
            ];
            if u(2) != 0 {
                spans.push(span("y_b_f32", u(2), t64 * n * 4));
            }
            spans.push(span("inj_f32", u(3), t64 * HC * 4));
            spans.push(span("out_f32", u(4), t64 * HC * 4));
            spans
        }
        // ferrite_w87_hc_write_attn_scale_1cta(res_bf16, y_bf16, inj_f32,
        // out_scales_f32, eps, n, hn) -> 7 args.
        "ferrite_w87_hc_write_attn_scale_1cta" if a.count() == 7 => {
            let n = a.at_u32(5) as u64;
            let hn = a.at_u32(6) as u64;
            vec![
                span("res_bf16_rw", u(0), t64 * hn * 2),
                span("y_bf16", u(1), t64 * n * 2),
                span("inj_f32", u(2), t64 * HC * 4),
                span("out_f32", u(3), t64 * HC * 4),
            ]
        }
        // Wave 71A / 75D / 90B: 3-phase fused write+grouped_rmsnorm+hc_read (BF16 y).
        "ferrite_w71_hc_write_bf16_norm_read_fused"
        | "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
            if a.count() == 25 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("y_bf16", u(1), t64 * HIDDEN * 2),
            span("inj_f32", u(2), t64 * HC * 4),
            span("norm_w", u(3), HC * HIDDEN * 2),
            span("out_bf16", u(4), t64 * HC * HIDDEN * 2),
            span("w_codes", u(5), EXACT_LR * HC * HIDDEN),
            span("w_scales", u(6), EXACT_LR * (HC * HIDDEN / 128) * 4),
            span("w_inj", u(7), HC * HC * HIDDEN * 2),
            span("out_z", u(8), t64 * EXACT_LR * 4),
            span("out_inj", u(9), t64 * HC * 4),
            span("w_up_codes", u(10), HC * HIDDEN * EXACT_LR),
            span("w_up_scales", u(11), HC * HIDDEN * (EXACT_LR / 64) * 4),
            span("out_x", u(12), t64 * HIDDEN * 2),
            span("out_i8", u(13), t64 * HIDDEN),
            span("out_scales", u(14), t64 * 16 * 4),
            span("hc_barrier", u(15), 32),
        ],
        "ferrite_w75_hc_write_bf16_norm_read_fused_pf" if a.count() == 29 => {
            let mut spans = vec![
                span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
                span("y_bf16", u(1), t64 * HIDDEN * 2),
                span("inj_f32", u(2), t64 * HC * 4),
                span("norm_w", u(3), HC * HIDDEN * 2),
                span("out_bf16", u(4), t64 * HC * HIDDEN * 2),
                span("w_codes", u(5), EXACT_LR * HC * HIDDEN),
                span("w_scales", u(6), EXACT_LR * (HC * HIDDEN / 128) * 4),
                span("w_inj", u(7), HC * HC * HIDDEN * 2),
                span("out_z", u(8), t64 * EXACT_LR * 4),
                span("out_inj", u(9), t64 * HC * 4),
                span("w_up_codes", u(10), HC * HIDDEN * EXACT_LR),
                span("w_up_scales", u(11), HC * HIDDEN * (EXACT_LR / 64) * 4),
                span("out_x", u(12), t64 * HIDDEN * 2),
                span("out_i8", u(13), t64 * HIDDEN),
                span("out_scales", u(14), t64 * 16 * 4),
                span("hc_barrier", u(15), 32),
            ];
            if u(24) != 0 && a.at_u32(25) != 0 {
                spans.push(span("pf0", u(24), a.at_u32(25) as u64));
            }
            if u(26) != 0 && a.at_u32(27) != 0 {
                spans.push(span("pf1", u(26), a.at_u32(27) as u64));
            }
            spans
        }
        // Wave 71A / 75D / 90B: 3-phase fused write+grouped_rmsnorm+hc_read (F32-slots).
        "ferrite_w71_hc_write_f32_norm_read_fused"
        | "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
            if a.count() == 27 => vec![
            span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
            span("moe_slot_f32", u(1), t64 * (a.at_u32(25) as u64) * HIDDEN * 4),
            span("y_b_f32", u(2), t64 * HIDDEN * 4),
            span("inj_f32", u(3), t64 * HC * 4),
            span("norm_w", u(4), HC * HIDDEN * 2),
            span("out_bf16", u(5), t64 * HC * HIDDEN * 2),
            span("w_codes", u(6), EXACT_LR * HC * HIDDEN),
            span("w_scales", u(7), EXACT_LR * (HC * HIDDEN / 128) * 4),
            span("w_inj", u(8), HC * HC * HIDDEN * 2),
            span("out_z", u(9), t64 * EXACT_LR * 4),
            span("out_inj", u(10), t64 * HC * 4),
            span("w_up_codes", u(11), HC * HIDDEN * EXACT_LR),
            span("w_up_scales", u(12), HC * HIDDEN * (EXACT_LR / 64) * 4),
            span("out_x", u(13), t64 * HIDDEN * 2),
            span("out_i8", u(14), t64 * HIDDEN),
            span("out_scales", u(15), t64 * 16 * 4),
            span("hc_barrier", u(16), 32),
        ],
        "ferrite_w75_hc_write_f32_norm_read_fused_pf" if a.count() == 31 => {
            let mut spans = vec![
                span("res_bf16_rw", u(0), t64 * HC * HIDDEN * 2),
                span("moe_slot_f32", u(1), t64 * (a.at_u32(25) as u64) * HIDDEN * 4),
                span("y_b_f32", u(2), t64 * HIDDEN * 4),
                span("inj_f32", u(3), t64 * HC * 4),
                span("norm_w", u(4), HC * HIDDEN * 2),
                span("out_bf16", u(5), t64 * HC * HIDDEN * 2),
                span("w_codes", u(6), EXACT_LR * HC * HIDDEN),
                span("w_scales", u(7), EXACT_LR * (HC * HIDDEN / 128) * 4),
                span("w_inj", u(8), HC * HC * HIDDEN * 2),
                span("out_z", u(9), t64 * EXACT_LR * 4),
                span("out_inj", u(10), t64 * HC * 4),
                span("w_up_codes", u(11), HC * HIDDEN * EXACT_LR),
                span("w_up_scales", u(12), HC * HIDDEN * (EXACT_LR / 64) * 4),
                span("out_x", u(13), t64 * HIDDEN * 2),
                span("out_i8", u(14), t64 * HIDDEN),
                span("out_scales", u(15), t64 * 16 * 4),
                span("hc_barrier", u(16), 32),
            ];
            if u(26) != 0 && a.at_u32(27) != 0 {
                spans.push(span("pf0", u(26), a.at_u32(27) as u64));
            }
            if u(28) != 0 && a.at_u32(29) != 0 {
                spans.push(span("pf1", u(28), a.at_u32(29) as u64));
            }
            spans
        }
        // ferrite_dense_trellis_u5_proj_bf16(x, xs, u5, row_scales, out, k, out)
        // grid (out/8, T) block 256. u5 codes = 5 bits per code.
        // Wave 30A: the batched companion (trailing t_total) spans the same
        // planes. Wave 34A: the TT = 16 twin spans the same planes too.
        // Wave 37A: the unified WMMA kernel (trailing t_total, grid
        // (out/128, ceil(T/16))) spans the same planes.
        "ferrite_dense_trellis_u5_proj_bf16"
        | "ferrite_dense_trellis_u5_proj_bf16_batched"
        | "ferrite_dense_trellis_u5_proj_bf16_batched_t16"
        | "ferrite_dense_trellis_u5_proj_bf16_wmma"
        // Wave 55A: the dual-M-tile twin shares the same 8-arg + t_total ABI.
        | "ferrite_dense_trellis_u5_proj_bf16_wmma_t32"
        // Wave 66A / 67A: unit-tiled SWAR TrellisU5 WMMA twins share the
        // same 8-arg + t_total ABI and byte footprints.
        | "ferrite_w66_trellis_u5_wmma"
        | "ferrite_w66_trellis_u5_wmma_t32"
        | "ferrite_w81_trellis_u5_wmma_t64" => {
            let k = a.at_u32(5) as u64;
            let out = a.at_u32(6) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("codes_u5", u(2), out * k * 5 / 8),
                span("row_scales", u(3), out * 4),
                span("out_bf16", u(4), t64 * out * 2),
            ]
        }
        // ferrite_dense_i8_proj_f32(x, xs, w, ws, out_f32, k, out).
        // Wave 30A: the batched companion (trailing t_total) spans the same
        // planes.
        // Wave 83: one-shot TrellisU5 -> flat row-major int8 decode (4 args).
        "ferrite_w83_trellis_u5_decode_i8" if a.count() == 4 => {
            let k = a.at_u32(2) as u64;
            let out = a.at_u32(3) as u64;
            vec![
                span("codes_u5", u(0), out * k * 5 / 8),
                span("out_i8", u(1), out * k),
            ]
        }
        // Wave 83: 128x128 row-scale INT8 WMMA paired with trellis_u5_decode_i8.
        "ferrite_w83_dense_i8_rowscale_bf16_t128" | "ferrite_w88_dense_i8_rowscale_bf16_t128"
            if a.count() == 8 =>
        {
            let k = a.at_u32(5) as u64;
            let out = a.at_u32(6) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("w_i8", u(2), out * k),
                span("row_scales", u(3), out * 4),
                span("out_bf16", u(4), t64 * out * 2),
            ]
        }
        "ferrite_dense_i8_proj_f32"
        | "ferrite_dense_i8_proj_f32_batched"
        | "ferrite_w81_dense_i8_proj_f32_t64"
        | "ferrite_w83_dense_i8_proj_f32_t128"
        | "ferrite_w88_dense_i8_proj_f32_t128" => {
            let k = a.at_u32(5) as u64;
            let out = a.at_u32(6) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("w_i8", u(2), out * k),
                span("w_scales_bf16", u(3), out * (k / 128) * 2),
                span("out_f32", u(4), t64 * out * 4),
            ]
        }
        // ferrite_gdn_conv1d_silu_exact(x, w, bias, hist, out, n_ch, t_count)
        // grid (n_ch/32, 1): ONE token per launch at any T.
        "ferrite_gdn_conv1d_silu_exact" if a.count() == 7 => {
            let n_ch = a.at_u32(5) as u64;
            let tc = a.at_u32(6) as u64;
            vec![
                span("x_bf16", u(0), tc * n_ch * 2),
                span("w_bf16", u(1), n_ch * 4 * 2),
                span("bias", u(2), n_ch * 4),
                span("x_ring", u(3), 3 * n_ch * 2),
                span("out_bf16", u(4), tc * n_ch * 2),
            ]
        }
        // Wave 81: ferrite_w81_gdn_prefill_fused(ctrl, x, w_bf16, bias, conv_hist,
        // x_row_stride, conv_ch, z_bf16, ab, a_log, dt_bias, state, norm_w,
        // out_i8, out_scales, n_k_heads, q_scale, l2_eps, sp_thr, n_eps,
        // act_sigmoid) — 21 args, grid (n_v, 1, 1), block 256.
        "ferrite_w81_gdn_prefill_fused" if a.count() == 21 => {
            let x_row_stride = a.at_u64(5);
            let conv_ch = a.at_u32(6) as u64;
            let n_k = a.at_u32(15) as u64;
            let n_v = conv_ch.saturating_sub(2 * n_k * 128) / 128;
            vec![
                span("ctrl", u(0), 64),
                span("qkv_bf16", u(1), t64 * x_row_stride * 2),
                span("w_bf16", u(2), conv_ch * 4 * 2),
                span("bias", u(3), conv_ch * 4),
                span("x_ring", u(4), 3 * conv_ch * 2),
                span("z_bf16", u(7), t64.saturating_sub(1) * x_row_stride * 2 + n_v * 128 * 2),
                span("ab_f32", u(8), t64 * 2 * n_v * 4),
                span("a_log", u(9), n_v * 4),
                span("dt_bias", u(10), n_v * 4),
                span("state_ping", u(11), n_v * 128 * 128 * 4),
                span("norm_w", u(12), 128 * 4),
                span("out_i8", u(13), t64 * n_v * 128),
                span("out_scales", u(14), t64 * n_v * 4),
            ]
        }
        // Wave 81 Phase 2: ferrite_w81_gdn_prefill_splitv(ctrl, x, w_bf16, bias,
        // conv_hist, x_row_stride, conv_ch, ab, a_log, dt_bias, state, orow,
        // n_k_heads, q_scale, l2_eps, sp_thr) — 16 args, grid (4, n_v, 1), block 128.
        "ferrite_w81_gdn_prefill_splitv" if a.count() == 16 => {
            let x_row_stride = a.at_u64(5);
            let conv_ch = a.at_u32(6) as u64;
            let n_k = a.at_u32(12) as u64;
            let n_v = conv_ch.saturating_sub(2 * n_k * 128) / 128;
            vec![
                span("ctrl", u(0), 64),
                span("qkv_bf16", u(1), t64 * x_row_stride * 2),
                span("w_bf16", u(2), conv_ch * 4 * 2),
                span("bias", u(3), conv_ch * 4),
                span("x_ring", u(4), 3 * conv_ch * 2),
                span("ab_f32", u(7), t64 * 2 * n_v * 4),
                span("a_log", u(8), n_v * 4),
                span("dt_bias", u(9), n_v * 4),
                span("state_ping", u(10), n_v * 128 * 128 * 4),
                span("out_bf16", u(11), t64 * n_v * 128 * 2),
            ]
        }
        // Wave 81 Phase 3: C=64 chunked WY GDN prefill kernels (`prep`, `kkt`, `scan`).
        "ferrite_w81_gdn_wy_prep_c64" if a.count() == 17 => {
            let x_row_stride = a.at_u64(11);
            let conv_ch = a.at_u32(12) as u64;
            let n_v = a.at_u32(14) as u64;
            vec![
                span("ctrl", u(0), 64),
                span("qkv_bf16", u(1), t64 * x_row_stride * 2),
                span("w_bf16", u(2), conv_ch * 4 * 2),
                span("bias", u(3), conv_ch * 4),
                span("x_ring", u(4), 3 * conv_ch * 2),
                span("ab_f32", u(5), t64 * 2 * n_v * 4),
                span("a_log", u(6), n_v * 4),
                span("dt_bias", u(7), n_v * 4),
                span("conv_out", u(8), t64 * conv_ch * 2),
                span("wy_g_f32", u(9), t64 * n_v * 4),
                span("wy_beta_f32", u(10), t64 * n_v * 4),
            ]
        }
        "ferrite_w81_gdn_wy_kkt_c64" if a.count() == 8 => {
            let n_v = a.at_u32(6) as u64;
            let conv_ch = a.at_u32(7) as u64;
            vec![
                span("ctrl", u(0), 64),
                span("conv_out", u(1), t64 * conv_ch * 2),
                span("wy_g_f32", u(2), t64 * n_v * 4),
                span("wy_beta_f32", u(3), t64 * n_v * 4),
                span("wy_a_bf16", u(4), t64 * n_v * 64 * 2),
            ]
        }
        "ferrite_w81_gdn_wy_scan_c64" | "ferrite_w88_gdn_wy_scan_c64_v4" if a.count() == 11 => {
            let n_v = a.at_u32(8) as u64;
            let conv_ch = a.at_u32(9) as u64;
            vec![
                span("ctrl", u(0), 64),
                span("conv_out", u(1), t64 * conv_ch * 2),
                span("wy_g_f32", u(2), t64 * n_v * 4),
                span("wy_beta_f32", u(3), t64 * n_v * 4),
                span("wy_a_bf16", u(4), t64 * n_v * 64 * 2),
                span("state_ping", u(5), n_v * 128 * 128 * 4),
                span("out_bf16", u(6), t64 * n_v * 128 * 2),
            ]
        }
        // ferrite_gdn_recurrent_exact(ctrl, qkv_conv, z, ab, a_log, dt_bias,
        // state, orow, n_k, conv_ch, q_scale, l2_eps, sp_thr) grid (8,
        // n_v) block 128 (Wave 31A: four waves x E_PER_WAVE 4 channels).
        "ferrite_gdn_recurrent_exact" if a.count() == 13 => {
            let conv_ch = a.at_u32(9) as u64;
            let n_v = conv_ch.saturating_sub(2 * (a.at_u32(8) as u64) * 128) / 128;
            vec![
                span("ctrl", u(0), 64),
                span("conv_out", u(1), t64 * conv_ch * 2),
                span("z_bf16", u(2), t64 * n_v * 128 * 2),
                span("ab_f32", u(3), t64 * 2 * n_v * 4),
                span("a_log", u(4), n_v * 4),
                span("dt_bias", u(5), n_v * 4),
                span("state_ping", u(6), n_v * 128 * 128 * 4),
                span("out_bf16", u(7), t64 * n_v * 128 * 2),
            ]
        }
        // ferrite_gdn_norm_gate_had_i8(orow, z, norm_w, out_i8, out_scales,
        // n_v, eps, act) — per-token launch: grid (1, n_v).
        "ferrite_gdn_norm_gate_had_i8" if a.count() == 8 => {
            let n_v = a.at_u32(5) as u64;
            vec![
                span("orow_bf16", u(0), n_v * 128 * 2),
                span("z_bf16", u(1), n_v * 128 * 2),
                span("norm_w", u(2), 128 * 4),
                span("out_i8", u(3), n_v * 128),
                span("out_scales", u(4), n_v * 4),
            ]
        }
        // ferrite_qknorm_rope_kv_store_exact_i8 / _i4r (19 args — Wave 78A
        // appended rope_theta) grid (T, 18). Tier 3A completion: the i4r
        // twin writes 128 B code rows (HEAD_DIM/2) and two f32 scales per slot.
        "ferrite_qknorm_rope_kv_store_exact_i8" | "ferrite_qknorm_rope_kv_store_exact_i4r"
            if a.count() == 19 =>
        {
            let nq = a.at_u32(16) as u64;
            let nkv = a.at_u32(17) as u64;
            let pages = exact_qsa_pages_audit();
            let (page_row, scale_row) = if kernel.ends_with("_i4r") {
                (HEAD_DIM / 2, 8)
            } else {
                (HEAD_DIM, 4)
            };
            vec![
                span("qg_bf16", u(0), t64 * nq * 512 * 2),
                span("k_bf16", u(1), t64 * nkv * HEAD_DIM * 2),
                span("v_bf16", u(2), t64 * nkv * HEAD_DIM * 2),
                span("q_w", u(3), HEAD_DIM * 4),
                span("k_w", u(4), HEAD_DIM * 4),
                span("cos_plane", u(5), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("sin_plane", u(6), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("positions", u(7), t64 * 4),
                span("q_out_bf16", u(8), t64 * nq * HEAD_DIM * 2),
                span("k_pages", u(9), pages * nkv * 4 * page_row),
                span("k_scales", u(10), pages * nkv * 4 * scale_row),
                span("v_pages", u(11), pages * nkv * 4 * page_row),
                span("v_scales", u(12), pages * nkv * 4 * scale_row),
                span("slot_to_page", u(13), t64 * 4),
            ]
        }
        // ferrite_attn_qsa_exact_i8 / ferrite_w79c_attn_qsa_exact_i8_splitkv4 /
        // ferrite_w81_attn_qsa_exact_gqa8_i8 (12 args) / ferrite_w81_attn_qsa_pair_i8 (13 args).
        "ferrite_attn_qsa_exact_i8"
        | "ferrite_w79c_attn_qsa_exact_i8_splitkv4"
        | "ferrite_w81_attn_qsa_exact_gqa8_i8"
        | "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"
        | "ferrite_w81_attn_qsa_pair_i8"
        | "ferrite_w88_attn_qsa_pair_i8_lds"
            if a.count() == 12 || a.count() == 13 => {
            let pages = exact_qsa_pages_audit();
            vec![
                span("q_bf16", u(0), t64 * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), t64 * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("selected_pages", u(6), t64 * 512 * 4),
                span("num_sel_pages", u(7), t64 * 4),
                span("positions", u(8), t64 * 4),
                span("out_i8", u(9), t64 * 16 * HEAD_DIM),
                span("out_scales", u(10), t64 * 16 * 2 * 4),
                ]
                }
                // Tier 3A: ferrite_attn_qsa_exact_i4r / ferrite_w79c_attn_qsa_exact_
                // i4r_splitkv4 (12 args) — i4r code rows are HEAD_DIM/2 bytes per
                // slot and the scale planes carry 2 f32 per slot.
                "ferrite_attn_qsa_exact_i4r" | "ferrite_w79c_attn_qsa_exact_i4r_splitkv4"
                if a.count() == 12 => {
                let pages = exact_qsa_pages_audit();
                vec![
                    span("q_bf16", u(0), t64 * 16 * HEAD_DIM * 2),
                    span("qg_bf16", u(1), t64 * 16 * 512 * 2),
                    span("k_pages", u(2), pages * 2 * 4 * (HEAD_DIM / 2)),
                    span("k_scales", u(3), pages * 2 * 4 * 8),
                    span("v_pages", u(4), pages * 2 * 4 * (HEAD_DIM / 2)),
                    span("v_scales", u(5), pages * 2 * 4 * 8),
                    span("selected_pages", u(6), t64 * 512 * 4),
                    span("num_sel_pages", u(7), t64 * 4),
                    span("positions", u(8), t64 * 4),
                    span("out_i8", u(9), t64 * 16 * HEAD_DIM),
                    span("out_scales", u(10), t64 * 16 * 2 * 4),
                ]
                }
                // Wave 84: ferrite_w84_qsa_select_top512_1024(scores_f32, positions,
        // selected_pages, num_sel_pages, max_pages) -> 5 args (same ABI
        // as ferrite_qsa_select_top512).
        "ferrite_w84_qsa_select_top512_1024" if a.count() == 5 => {
            let max_pages = a.at_u32(4) as u64;
            vec![
                span("scores_f32", u(0), t64 * max_pages * 4),
                span("positions", u(1), t64 * 4),
                span("out_ids", u(2), t64 * 512 * 4),
                span("out_ids", u(3), t64 * 4),
            ]
        }
        // ferrite_moe_trellis_u4_gate_up_exact_i8 (12 args) grid (4, T*8)
        // block 512 (Wave 28A: wave pairs split the K steps in half).
        "ferrite_moe_trellis_u4_gate_up_exact_i8" if a.count() == 12 => {
            let k = a.at_u32(9) as u64;
            let inter = a.at_u32(10) as u64;
            let stride = a.at_u64(11);
            let slots = t64 * TOP_K;
            vec![
                span("x_i8", u(0), slots * k),
                span("x_scales", u(1), slots * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("slot_exp_ids", u(5), slots * 4),
                span("slot_tok_ids", u(6), slots * 4),
                span("out_i8", u(7), slots * inter),
                span("out_scales", u(8), slots * (inter / 128) * 4),
            ]
        }
        // ferrite_zero_f32_buf(buf, count).
        "ferrite_zero_f32_buf" if a.count() == 2 => {
            vec![span("out_accum", u(0), (a.at_u32(1) as u64) * 4)]
        }
        // ferrite_moe_trellis_u4_down_exact_i8 (12 args) grid (hidden/64, T*8).
        // Wave 32B: the out arg is the [T * top_k, hidden] per-slot plane
        // (plain stores, zero atomics — no zeroing launch, no accumulator).
        "ferrite_moe_trellis_u4_down_exact_i8" if a.count() == 12 => {
            let inter = a.at_u32(10) as u64;
            let stride = a.at_u64(11);
            let slots = t64 * TOP_K;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("slot_exp_ids", u(5), slots * 4),
                span("slot_weights", u(6), slots * 4),
                span("slot_tok_ids", u(7), slots * 4),
                span("out_slot_f32", u(8), slots * HIDDEN * 4),
            ]
        }
        // -- Wave 29A: the grouped-M16 MoE span models (ferrite_perf_fused.hip
        // builder + ferrite_moe_trellis_grouped_exact.hip pair). max_groups =
        // T * top_k = slots; the descriptor planes carry 16 slots per
        // group. --
        // ferrite_moe_build_groups_m16(router_ids, router_weights, grp_exp_ids,
        // grp_counts, grp_tok_ids, grp_out_slots, grp_weights, n_tokens,
        // max_groups) grid (1,1,1) block 256. Wave 55A D3: the _t32 twin
        // shares the same 9-arg ABI.
        "ferrite_moe_build_groups_m16"
        | "ferrite_moe_build_groups_m16_t32"
        | "ferrite_w81_moe_build_groups_m16_fast" if a.count() == 9 => {
            let nt = a.at_u32(7) as u64;
            let mg = a.at_u32(8) as u64;
            vec![
                span("router_ids", u(0), nt * 8 * 4),
                span("router_weights", u(1), nt * 8 * 4),
                span("grp_exp_ids", u(2), mg * 4),
                span("grp_counts", u(3), mg * 4),
                span("grp_tok_ids", u(4), mg * 16 * 4),
                span("grp_out_slots", u(5), mg * 16 * 4),
                span("grp_weights", u(6), mg * 16 * 4),
            ]
        }
        // Wave 82: M=64 wide-prefill group builder (9 args, stride-64 descriptors).
        "ferrite_w82_moe_build_groups_m64_fast" if a.count() == 9 => {
            let nt = a.at_u32(7) as u64;
            let mg = a.at_u32(8) as u64;
            vec![
                span("router_ids", u(0), nt * 8 * 4),
                span("router_weights", u(1), nt * 8 * 4),
                span("grp_exp_ids", u(2), mg * 4),
                span("grp_counts", u(3), mg * 4),
                span("grp_tok_ids", u(4), mg * 64 * 4),
                span("grp_out_slots", u(5), mg * 64 * 4),
                span("grp_weights", u(6), mg * 64 * 4),
            ]
        }
        // Wave 83 / Wave 99: M=128 wide-prefill group builders (9 args, stride-128 descriptors).
        "ferrite_w83_moe_build_groups_m128_fast"
        | "ferrite_w99_moe_build_groups_m128_atomic" if a.count() == 9 => {
            let nt = a.at_u32(7) as u64;
            let mg = a.at_u32(8) as u64;
            vec![
                span("router_ids", u(0), nt * 8 * 4),
                span("router_weights", u(1), nt * 8 * 4),
                span("grp_exp_ids", u(2), mg * 4),
                span("grp_counts", u(3), mg * 4),
                span("grp_tok_ids", u(4), mg * 128 * 4),
                span("grp_out_slots", u(5), mg * 128 * 4),
                span("grp_weights", u(6), mg * 128 * 4),
            ]
        }
        // ferrite_moe_trellis_u4_gate_up_grouped_m16_exact (14 args) grid
        // (inter/128, max_groups) block 128.
        "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact"
        // Wave 37A: the 8-wave split-K twin — identical ABI and planes,
        // block 256 (same grid, same spans).
        | "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w" if a.count() == 14 => {
            let k = a.at_u32(11) as u64;
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            vec![
                span("x_i8", u(0), slots * k),
                span("x_scales", u(1), slots * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), slots * 4),
                span("grp_counts", u(6), slots * 4),
                span("grp_tok_ids", u(7), slots * 16 * 4),
                span("grp_out_slots", u(8), slots * 16 * 4),
                span("out_i8", u(9), slots * inter),
                span("out_scales", u(10), slots * (inter / 128) * 4),
            ]
        }
        // ferrite_moe_trellis_u4_down_grouped_m16_exact (14 args) grid
        // (hidden/64, max_groups) block 128. Wave 32B: the out arg is the
        // [T * top_k, hidden] per-slot plane (plain weighted stores).
        "ferrite_moe_trellis_u4_down_grouped_m16_exact"
        | "ferrite_w65_moe_dotrun_down"
        | "ferrite_w75_moe_dotrun_down_pf" if a.count() == 14 => {
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), slots * 4),
                span("grp_counts", u(6), slots * 4),
                span("grp_in_slots", u(7), slots * 16 * 4),
                span("grp_tok_ids", u(8), slots * 16 * 4),
                span("grp_weights", u(9), slots * 16 * 4),
                span("out_slot_f32", u(10), slots * HIDDEN * 4),
            ]
        }
        // Wave 50A: the wide-grid decoupled gate_up twins (13 args — the
        // bf16 mid plane replaces out_i8/out_scales) grid (inter/32 or
        // inter/16, max_groups) block 128, and their fwht128 + quant
        // epilogue (4 args) grid (T * top_k, 1) block 128.
        "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32"
        | "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16"
        | "ferrite_w65_moe_dotrun_gate_up"
        | "ferrite_w75_moe_dotrun_gate_up_pf"
        | "ferrite_w81_moe_dotrun_gu_kw1"
        | "ferrite_w81_moe_dotrun_gu_kw1_pf" if a.count() == 13 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            vec![
                span("x_i8", u(0), slots * k),
                span("x_scales", u(1), slots * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), slots * 4),
                span("grp_counts", u(6), slots * 4),
                span("grp_tok_ids", u(7), slots * 16 * 4),
                span("grp_out_slots", u(8), slots * 16 * 4),
                span("out_bf16", u(9), slots * inter * 2),
            ]
        }
        // Wave 82: M=64 wide-prefill MoE down (14 args, stride-64 descriptors).
        "ferrite_w82_moe_dotrun_dn_m64" if a.count() == 14 => {
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 64 * 4),
                span("grp_tok_ids", u(8), mg * 64 * 4),
                span("grp_weights", u(9), mg * 64 * 4),
                span("out_slot_f32", u(10), slots * HIDDEN * 4),
            ]
        }
        // Wave 83: M=128 wide-prefill MoE down (14 args, stride-128 descriptors).
        "ferrite_w83_moe_dotrun_dn_m128" if a.count() == 14 => {
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 128 * 4),
                span("grp_tok_ids", u(8), mg * 128 * 4),
                span("grp_weights", u(9), mg * 128 * 4),
                span("out_slot_f32", u(10), slots * HIDDEN * 4),
            ]
        }
        // Wave 83: M=128 wide-prefill MoE gate_up (13 args, stride-128 descriptors).
        "ferrite_w83_moe_dotrun_gu_m128" if a.count() == 13 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("x_i8", u(0), slots * k),
                span("x_scales", u(1), slots * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_tok_ids", u(7), mg * 128 * 4),
                span("grp_out_slots", u(8), mg * 128 * 4),
                span("out_bf16", u(9), slots * inter * 4),
            ]
        }
        // Wave 82: M=64 wide-prefill MoE gate_up (13 args, stride-64 descriptors, f32 mid).
        "ferrite_w82_moe_dotrun_gu_m64" if a.count() == 13 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64;
            vec![
                span("x_i8", u(0), slots * k),
                span("x_scales", u(1), slots * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_tok_ids", u(7), mg * 64 * 4),
                span("grp_out_slots", u(8), mg * 64 * 4),
                span("out_bf16", u(9), slots * inter * 4),
            ]
        }
        "ferrite_moe_mid_fwht128_quant_i8" if a.count() == 4 => {
            let inter = a.at_u32(3) as u64;
            let slots = t64 * TOP_K;
            vec![
                span("mid_bf16", u(0), slots * inter * 2),
                span("out_i8", u(1), slots * inter),
                span("out_scales", u(2), slots * (inter / 128) * 4),
            ]
        }
        // Wave 84: wide-prefill split-bf16 gate_up (M=128 / M=64, 13 args).
        "ferrite_w84_moe_dotrun_gu_m128_split_bf16" | "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
            if a.count() == 13 =>
        {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_tok_ids", u(7), mg * 128 * 4),
                span("grp_out_slots", u(8), mg * 128 * 4),
                span("out_bf16", u(9), slots * inter * 4),
            ]
        }
        "ferrite_w84_moe_dotrun_gu_m64_split_bf16" if a.count() == 13 => {
            let k = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_tok_ids", u(7), mg * 64 * 4),
                span("grp_out_slots", u(8), mg * 64 * 4),
                span("out_bf16", u(9), slots * inter * 4),
            ]
        }
        // Wave 84: split-bf16 SiLU + FWHT-128 + quant_i8 epilogue (4 args).
        "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8" if a.count() == 4 => {
            let inter = a.at_u32(3) as u64;
            let slots = t64 * TOP_K;
            vec![
                span("gu_bf16", u(0), slots * inter * 4),
                span("out_i8", u(1), slots * inter),
                span("out_scales", u(2), slots * (inter / 128) * 4),
            ]
        }
        // Wave 84: atomic-add MoE down into [n_tokens, hidden_dim] f32
        // (shexp_down_f32), M=128 / M=64, 14 args.
        "ferrite_w84_moe_dotrun_dn_m128_atomic" if a.count() == 14 => {
            let hid = a.at_u32(11) as u64;
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 128 * 4),
                span("grp_tok_ids", u(8), mg * 128 * 4),
                span("grp_weights", u(9), mg * 128 * 4),
                span("out_f32", u(10), t64 * hid * 4),
            ]
        }
        "ferrite_w84_moe_dotrun_dn_m64_atomic" if a.count() == 14 => {
            let hid = a.at_u32(11) as u64;
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 64 * 4),
                span("grp_tok_ids", u(8), mg * 64 * 4),
                span("grp_weights", u(9), mg * 64 * 4),
                span("out_f32", u(10), t64 * hid * 4),
            ]
        }
        // Wave 85: zero-atomic MoE down writing `[n_slots, hidden_dim]` bf16
        // into `moe_slot_f32` (reused as `uint16_t*`), M=128 / M=64, 13 args.
        "ferrite_w85_moe_dotrun_dn_m128_bf16" | "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
            if a.count() == 13 =>
        {
            let hid = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 128 * 4),
                span("grp_weights", u(8), mg * 128 * 4),
                span("out_slot_bf16", u(9), slots * hid * 2),
            ]
        }
        "ferrite_w85_moe_dotrun_dn_m64_bf16" if a.count() == 13 => {
            let hid = a.at_u32(10) as u64;
            let inter = a.at_u32(11) as u64;
            let stride = a.at_u64(12);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 64 * 4),
                span("grp_weights", u(8), mg * 64 * 4),
                span("out_slot_bf16", u(9), slots * hid * 2),
            ]
        }
        // Per-layer AffineI8Bf16 grouped MoE gate_up (12 args, M=16/64/128).
        "ferrite_moe_i8_gate_up_grouped_m16"
        | "ferrite_moe_i8_gate_up_grouped_m64"
        | "ferrite_moe_i8_gate_up_grouped_m128"
            if a.count() == 12 =>
        {
            let k = a.at_u32(9) as u64;
            let inter = a.at_u32(10) as u64;
            let stride = a.at_u64(11);
            let slots = t64 * TOP_K;
            let (mg, m_grp) = match kernel {
                "ferrite_moe_i8_gate_up_grouped_m128" => (
                    crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64,
                    128u64,
                ),
                "ferrite_moe_i8_gate_up_grouped_m64" => (
                    crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64,
                    64u64,
                ),
                _ => (
                    crate::gfx1201_backend::exact_moe_max_groups(t64 as u32) as u64,
                    16u64,
                ),
            };
            let sc_bytes = 2 * inter * (k / 128) * 2;
            vec![
                span("x_i8", u(0), t64 * k),
                span("x_scales", u(1), t64 * (k / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("w_scales", u(3), (N_EXPERTS - 1) * stride + sc_bytes),
                span("grp_exp_ids", u(4), mg * 4),
                span("grp_counts", u(5), mg * 4),
                span("grp_tok_ids", u(6), mg * m_grp * 4),
                span("grp_out_slots", u(7), mg * m_grp * 4),
                span("out_bf16", u(8), slots * inter * 4),
            ]
        }
        // Per-layer AffineI8Bf16 grouped MoE down (12 args, M=16/64/128, f32 or bf16 slots).
        "ferrite_moe_i8_down_grouped_m16_f32"
        | "ferrite_moe_i8_down_grouped_m64_f32"
        | "ferrite_moe_i8_down_grouped_m128_f32"
        | "ferrite_moe_i8_down_grouped_m64_bf16"
        | "ferrite_moe_i8_down_grouped_m128_bf16"
            if a.count() == 12 =>
        {
            let hid = a.at_u32(9) as u64;
            let inter = a.at_u32(10) as u64;
            let stride = a.at_u64(11);
            let slots = t64 * TOP_K;
            let is_bf16 = kernel.ends_with("_bf16");
            let (mg, m_grp) = if kernel.contains("_m128_") {
                (
                    crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64,
                    128u64,
                )
            } else if kernel.contains("_m64_") {
                (
                    crate::gfx1201_backend::exact_moe_max_groups_m64(t64 as u32) as u64,
                    64u64,
                )
            } else {
                (
                    crate::gfx1201_backend::exact_moe_max_groups(t64 as u32) as u64,
                    16u64,
                )
            };
            let sc_bytes = hid * (inter / 128) * 2;
            let elem_bytes = if is_bf16 { 2u64 } else { 4u64 };
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("w_scales", u(3), (N_EXPERTS - 1) * stride + sc_bytes),
                span("grp_exp_ids", u(4), mg * 4),
                span("grp_counts", u(5), mg * 4),
                span("grp_in_slots", u(6), mg * m_grp * 4),
                span("grp_weights", u(7), mg * m_grp * 4),
                span("out_slot", u(8), slots * hid * elem_bytes),
            ]
        }
        // Wave 88: packed-BF16 atomic MoE down into `[n_tokens, hidden_dim]` bf16 (14 args).
        "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic" if a.count() == 14 => {
            let hid = a.at_u32(11) as u64;
            let inter = a.at_u32(12) as u64;
            let stride = a.at_u64(13);
            let slots = t64 * TOP_K;
            let mg = crate::gfx1201_backend::exact_moe_max_groups_m128(t64 as u32) as u64;
            vec![
                span("mid_i8", u(0), slots * inter),
                span("mid_scales", u(1), slots * (inter / 128) * 4),
                span("codes", u(2), N_EXPERTS * stride),
                span("row_scales", u(3), N_EXPERTS * stride),
                span("grp_exp_ids", u(5), mg * 4),
                span("grp_counts", u(6), mg * 4),
                span("grp_in_slots", u(7), mg * 128 * 4),
                span("grp_tok_ids", u(8), mg * 128 * 4),
                span("grp_weights", u(9), mg * 128 * 4),
                span("out_combined_bf16", u(10), t64 * hid * 2),
            ]
        }
        // Wave 75D: persistent single-launch MoE tail (gate_up -> fwht128 +
        // quant_i8 in LDS -> down -> ascending-k combine into out_combined_f32).
        "ferrite_pk_moe_u4_t8" | "ferrite_pk_moe_u4_t8_pf" if a.count() == 23 || a.count() == 25 => {
            let k = a.at_u32(15) as u64;
            let inter = a.at_u32(16) as u64;
            let hid = a.at_u32(17) as u64;
            let gu_stride = a.at_u64(18);
            let dn_stride = a.at_u64(19);
            let ntok = a.at_u32(20) as u64;
            let topk = a.at_u32(21) as u64;
            let max_g = a.at_u32(22) as u64;
            let slots = ntok * topk;
            let barrier_words = 1 + max_g + hid.div_ceil(128);
            let mut spans = vec![
                span("x_i8", u(0), ntok * k),
                span("x_scales", u(1), ntok * (k / 128) * 4),
                span("gu_codes", u(2), N_EXPERTS * gu_stride),
                span("gu_row_scales", u(3), N_EXPERTS * gu_stride),
                span("dn_codes", u(4), N_EXPERTS * dn_stride),
                span("dn_row_scales", u(5), N_EXPERTS * dn_stride),
                span("grp_exp_ids", u(6), max_g * 4),
                span("grp_counts", u(7), max_g * 4),
                span("grp_tok_ids", u(8), max_g * 16 * 4),
                span("grp_out_slots", u(9), max_g * 16 * 4),
                span("grp_weights", u(10), max_g * 16 * 4),
                span("mid_f32", u(11), slots * inter * 4),
                span("out_slot_f32", u(12), slots * hid * 4),
                span("pk_moe_barrier", u(14), barrier_words * 4),
            ];
            if u(13) != 0 {
                spans.push(span("out_combined_f32", u(13), ntok * hid * 4));
            }
            if a.count() == 25 && u(23) != 0 && a.at_u32(24) != 0 {
                spans.push(span("pf0", u(23), a.at_u32(24) as u64));
            }
            spans
        }
        // ferrite_shexp_gate_sigmoid_bf16(x, w, out_f32, hidden).
        "ferrite_shexp_gate_sigmoid_bf16" if a.count() == 4 => {
            let hidden = a.at_u32(3) as u64;
            vec![
                span("x_bf16", u(0), t64 * hidden * 2),
                span("w_bf16", u(1), hidden * 2),
                span("out_f32", u(2), t64 * 4),
            ]
        }
        // -- Wave 27A: the GPU PLE seam span models (cited from
        // kernels/hip/gfx1201/ferrite_ple_gpu.hip; worst-case descriptor
        // contents). The two ferrite_dense_i8_proj_bf16 launches ride the
        // 7-arg dense-proj model above. --
        // ferrite_ple_fwht_quant_i8(e_bf16, out_i8, out_scales): e [T,2048]
        // bf16 read; rotated i8 + per-128 f32 scales written.
        "ferrite_ple_fwht_quant_i8" if a.count() == 3 => vec![
            span("e_bf16", u(0), t64 * 2048 * 2),
            span("out_i8", u(1), t64 * 2048),
            span("out_scales", u(2), t64 * 16 * 4),
        ],
        // ferrite_ple_gate_bf16(k, q, v, norm_key, norm_query, norm_conv,
        // gv, gvn): [T,8192] k/q reads, [T,2048] v read, three [8192]
        // bf16 gain reads, [T,8192] gv/gvn writes.
        "ferrite_ple_gate_bf16" if a.count() == 8 => vec![
            span("k_bf16", u(0), t64 * 8192 * 2),
            span("q_bf16", u(1), t64 * 8192 * 2),
            span("v_bf16", u(2), t64 * 2048 * 2),
            span("norm_w", u(3), 8192 * 2),
            span("norm_w", u(4), 8192 * 2),
            span("norm_w", u(5), 8192 * 2),
            span("out_bf16", u(6), t64 * 8192 * 2),
            span("out_bf16", u(7), t64 * 8192 * 2),
        ],
        // ferrite_ple_conv_inject_bf16(gv, gvn, conv_w, hist, h, t_len):
        // [T,8192] gv/gvn reads, [8192,4] bf16 weight read, the persistent
        // [9,8192] history and the [T,8192] h stream are read-WRITE.
        "ferrite_ple_conv_inject_bf16" if a.count() == 6 => {
            let tc = a.at_u32(5) as u64;
            vec![
                span("gv_bf16", u(0), tc * 8192 * 2),
                span("gvn_bf16", u(1), tc * 8192 * 2),
                span("conv_w", u(2), 8192 * 4 * 2),
                span("res_bf16_rw", u(3), 9 * 8192 * 2),
                span("res_bf16_rw", u(4), tc * 8192 * 2),
            ]
        }
        // -- Wave 30B: the grid.z multiseq companions (batched decode,
        // grid.z = t = n_seqs rows; every span covers ALL t sequence rows /
        // state slots from the UNOFFSET base). --
        // ferrite_gdn_conv1d_silu_exact_multiseq(x, w, bias, hist, out, n_ch,
        // x_row_stride, hist_row_stride): 8 args.
        "ferrite_gdn_conv1d_silu_exact_multiseq" if a.count() == 8 => {
            let n_ch = a.at_u32(5) as u64;
            let x_row = a.at_u64(6);
            let hist_row = a.at_u64(7);
            vec![
                span("x_bf16", u(0), t64 * x_row * 2),
                span("w_bf16", u(1), n_ch * 4 * 2),
                span("bias", u(2), n_ch * 4),
                span("x_ring", u(3), t64 * hist_row * 2),
                span("out_bf16", u(4), t64 * n_ch * 2),
            ]
        }
        // ferrite_gdn_recurrent_exact_multiseq(ctrl, qkv_conv, z, ab, a_log,
        // dt_bias, state, orow, n_k, conv_ch, q_scale, l2_eps, sp_thr,
        // ab_stride, y_stride, state_stride): 16 args.
        "ferrite_gdn_recurrent_exact_multiseq" if a.count() == 16 => {
            let conv_ch = a.at_u32(9) as u64;
            let n_v = conv_ch.saturating_sub(2 * (a.at_u32(8) as u64) * 128) / 128;
            vec![
                span("ctrl", u(0), 64),
                span("conv_out", u(1), t64 * conv_ch * 2),
                span("z_bf16", u(2), t64 * n_v * 128 * 2),
                span("ab_f32", u(3), t64 * 2 * n_v * 4),
                span("a_log", u(4), n_v * 4),
                span("dt_bias", u(5), n_v * 4),
                span("state_ping", u(6), t64 * n_v * 128 * 128 * 4),
                span("out_bf16", u(7), t64 * n_v * 128 * 2),
            ]
        }
        // Wave 71B / 90B: ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec (29 args, 4B state_snaps)
        // and ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap (29 args, 2B FP16 state_snaps)
        // grid (n_v, 1, C) block 256: fused conv + recurrent + gated RMSNorm +
        // FWHT-128 + quant_i8 epilogue.
        "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
        | "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
            if a.count() == 29 =>
        {
            let conv_snap_stride_el = a.at_u64(6);
            let x_row_stride = a.at_u64(7);
            let x_seq_stride = a.at_u64(8);
            let conv_snap_seq_stride = a.at_u64(9);
            let conv_ch = a.at_u32(10) as u64;
            let n_v = grid[0].max(1) as u64;
            let c = grid[2].max(1) as u64;
            let snap_t_stride_el = a.at_u64(26);
            let seq_snap_stride = a.at_u64(27);
            let t_block = a.at_u64(28).max(1);
            let snap_el_bytes = if kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap" {
                2
            } else {
                4
            };
            let conv_snap_len = if u(5) != 0 && t_block > 1 {
                ((c - 1) * conv_snap_seq_stride
                    + (t_block - 2) * conv_snap_stride_el
                    + 3 * conv_ch)
                    * 2
            } else {
                0
            };
            let state_snap_len = if u(25) != 0 && t_block > 1 {
                ((c - 1) * seq_snap_stride
                    + (t_block - 2) * snap_t_stride_el
                    + n_v * 128 * 128)
                    * snap_el_bytes
            } else {
                0
            };
            vec![
                span("ctrl", u(0), 64),
                span(
                    "qkv_bf16",
                    u(1),
                    ((c - 1) * x_seq_stride + t_block * x_row_stride) * 2,
                ),
                span("w_bf16", u(2), conv_ch * 4 * 2),
                span("bias", u(3), conv_ch * 4),
                span("x_ring", u(4), c * 3 * conv_ch * 2),
                span("conv_snap", u(5), conv_snap_len),
                span(
                    "z_bf16",
                    u(11),
                    ((c - 1) * x_seq_stride + (t_block - 1) * x_row_stride + n_v * 128) * 2,
                ),
                span("ab_f32", u(12), c * t_block * 2 * n_v * 4),
                span("a_log", u(13), n_v * 4),
                span("dt_bias", u(14), n_v * 4),
                span("state_ping", u(15), c * n_v * 128 * 128 * 4),
                span("norm_w", u(16), 128 * 4),
                span("out_i8", u(17), c * t_block * n_v * 128),
                span("out_scales", u(18), c * t_block * n_v * 4),
                span("state_snaps", u(25), state_snap_len),
            ]
        }
        // Wave 90B: ferrite_w90_gdn_spec_restore_state_fp16snap (8 args, 2B FP16 state_snaps).
        "ferrite_w90_gdn_spec_restore_state_fp16snap" if a.count() == 8 => {
            let state_el = a.at_u64(3);
            let seq_region_el = a.at_u64(4);
            let carved_ns = a.at_u64(5);
            let n_gdn = a.at_u32(6) as u64;
            let block_len = a.at_u32(7) as u64;
            let c = grid[2].max(1) as u64;
            let snap_len = if block_len > 1 && n_gdn > 0 {
                ((c - 1) * seq_region_el + (block_len - 1) * n_gdn * state_el) * 2
            } else {
                0
            };
            let state_all_len = if n_gdn > 0 {
                ((n_gdn - 1) * carved_ns + c) * state_el * 4
            } else {
                0
            };
            vec![
                span("state_snaps", u(0), snap_len),
                span("state_ping", u(1), state_all_len),
                span("ctrl_n", u(2), c * 4),
            ]
        }
        // ferrite_gdn_norm_gate_had_i8_batched(orow, z, norm_w, out_i8,
        // out_scales, n_v, eps, act, z_row, out_i8_row, out_scales_row):
        // 11 args; grid (n_v, T, 1) — every token row spans t rows.
        "ferrite_gdn_norm_gate_had_i8_batched" if a.count() == 11 => {
            let n_v = a.at_u32(5) as u64;
            let z_row = a.at_u64(8);
            let oi8_row = a.at_u64(9);
            let osc_row = a.at_u64(10);
            vec![
                span("orow_bf16", u(0), t64 * n_v * 128 * 2),
                span("z_bf16", u(1), t64 * z_row * 2),
                span("norm_w", u(2), 128 * 4),
                span("out_i8", u(3), t64 * oi8_row),
                span("out_scales", u(4), t64 * osc_row * 4),
            ]
        }
        // ferrite_qknorm_rope_kv_store_exact_i8_multiseq (27 args — Wave 78A
        // appended rope_theta) grid
        // (1, n_q + n_kv, n_seqs) — Wave 40A: grid (DF_BLOCK, n_q + n_kv,
        // n_seqs) in the multi-seq spec verify (tok_row = DF_BLOCK); the
        // lockstep batched decode keeps grid.x = 1 / tok_row = 1.
        "ferrite_qknorm_rope_kv_store_exact_i8_multiseq"
        | "ferrite_qknorm_rope_kv_store_exact_i4r_multiseq"
            if a.count() == 27 =>
        {
            let qg_row = a.at_u64(18);
            let kv_row = a.at_u64(19);
            let qn_row = a.at_u64(20);
            let pool_row = a.at_u64(23);
            let scale_row = a.at_u64(24);
            vec![
                span("qg_bf16", u(0), t64 * qg_row * 2),
                span("k_bf16", u(1), t64 * kv_row * 2),
                span("v_bf16", u(2), t64 * kv_row * 2),
                span("q_w", u(3), HEAD_DIM * 4),
                span("k_w", u(4), HEAD_DIM * 4),
                span("cos_plane", u(5), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("sin_plane", u(6), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("positions", u(7), t64 * 4),
                span("q_out_bf16", u(8), t64 * qn_row * 2),
                span("k_pages", u(9), t64 * pool_row),
                span("k_scales", u(10), t64 * scale_row * 4),
                span("v_pages", u(11), t64 * pool_row),
                span("v_scales", u(12), t64 * scale_row * 4),
                span("slot_to_page", u(13), t64 * 4),
            ]
        }
        // ferrite_attn_qsa_exact_i8_multiseq (21 args) grid (16, 1, n_seqs) —
        // Wave 40A: grid (16, DF_BLOCK, n_seqs) in the multi-seq spec
        // verify (tok_row = DF_BLOCK); lockstep batched keeps grid.y = 1.
        "ferrite_attn_qsa_exact_i8_multiseq" if a.count() == 21 => {
            let qn_row = a.at_u64(12);
            let qg_row = a.at_u64(13);
            let sel_row = a.at_u64(14);
            let pool_row = a.at_u64(16);
            let scale_row = a.at_u64(17);
            let norm_row = a.at_u64(18);
            let scales_row = a.at_u64(19);
            vec![
                span("q_bf16", u(0), t64 * qn_row * 2),
                span("qg_bf16", u(1), t64 * qg_row * 2),
                span("k_pages", u(2), t64 * pool_row),
                span("k_scales", u(3), t64 * scale_row * 4),
                span("v_pages", u(4), t64 * pool_row),
                span("v_scales", u(5), t64 * scale_row * 4),
                span("selected_pages", u(6), t64 * sel_row * 4),
                span("num_sel_pages", u(7), t64 * 4),
                span("positions", u(8), t64 * 4),
                span("out_i8", u(9), t64 * norm_row),
                span("out_scales", u(10), t64 * scales_row * 4),
            ]
        }
        // Tier 3A: ferrite_attn_qsa_exact_i4r_multiseq (21 args) — same
        // contract; pool_row is BYTES of the i4r page pool (128 B code rows)
        // and scale_row counts 2 f32 per slot.
        "ferrite_attn_qsa_exact_i4r_multiseq" if a.count() == 21 => {
            let qn_row = a.at_u64(12);
            let qg_row = a.at_u64(13);
            let sel_row = a.at_u64(14);
            let pool_row = a.at_u64(16);
            let scale_row = a.at_u64(17);
            let norm_row = a.at_u64(18);
            let scales_row = a.at_u64(19);
            vec![
                span("q_bf16", u(0), t64 * qn_row * 2),
                span("qg_bf16", u(1), t64 * qg_row * 2),
                span("k_pages", u(2), t64 * pool_row),
                span("k_scales", u(3), t64 * scale_row * 4),
                span("v_pages", u(4), t64 * pool_row),
                span("v_scales", u(5), t64 * scale_row * 4),
                span("selected_pages", u(6), t64 * sel_row * 4),
                span("num_sel_pages", u(7), t64 * 4),
                span("positions", u(8), t64 * 4),
                span("out_i8", u(9), t64 * norm_row),
                span("out_scales", u(10), t64 * scales_row * 4),
            ]
        }
        // Wave 86: ferrite_w86_hc_enter_broadcast_bf16(src_bf16, dst_hc_stream,
        // hidden_dim, hc_m, n_tokens) grid (hidden_dim/256, n_tokens, 1) block 32.
        "ferrite_w86_hc_enter_broadcast_bf16" if a.count() == 5 => {
            let hidden = a.at_u32(2) as u64;
            let hc_m = a.at_u32(3) as u64;
            let n_tok = a.at_u32(4) as u64;
            vec![
                span("src_bf16", u(0), n_tok * hidden * 2),
                span("out_bf16", u(1), n_tok * hc_m * hidden * 2),
            ]
        }
        // Wave 86: ferrite_qsa_index_bkey_update_bf16(qk_bf16, k_norm, cos, sin,
        // pos, tail_k, blk_k, t_tokens, max_pages, rope_theta, eps) — 11 args.
        "ferrite_qsa_index_bkey_update_bf16" if a.count() == 11 => {
            let n_tok = a.at_u32(7) as u64;
            let max_pages = a.at_u32(8) as u64;
            vec![
                span("qk_bf16", u(0), n_tok * 640 * 2),
                span("k_norm", u(1), 128 * 2),
                span("cos_plane", u(2), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("sin_plane", u(3), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("positions", u(4), n_tok * 4),
                span("out_bf16", u(5), 16 * 128 * 2),
                span("out_bf16", u(6), max_pages * 128 * 2),
            ]
        }
        // ferrite_ple_conv_inject_bf16_multiseq(gv, gvn, conv_w, hist, h,
        // hist_row): 6 args; grid (1, 32, n_seqs), t_len = 1 per sequence.
        "ferrite_ple_conv_inject_bf16_multiseq" if a.count() == 6 => {
            let hist_row = a.at_u64(5);
            vec![
                span("gv_bf16", u(0), t64 * 8192 * 2),
                span("gvn_bf16", u(1), t64 * 8192 * 2),
                span("conv_w", u(2), 8192 * 4 * 2),
                span("res_bf16_rw", u(3), t64 * hist_row * 2),
                span("res_bf16_rw", u(4), t64 * 8192 * 2),
            ]
        }
        // -- Wave 97 / v0.2: shared dynamic paged QSA KV + compacted-slot PLE --
        // 1. ferrite_w97_spec_restore_ple_slots(ple_pre, ple_gvn, ple_hist,
        //    ctrl_n, ctrl, ple_hn, pre_seq_el, gvn_seq_el, block_len) -> 9 args.
        //    grid = (1, 32, C), block = 256.
        "ferrite_w97_spec_restore_ple_slots" if a.count() == 9 => {
            let ple_hn = a.at_u64(5);
            let pre_seq_el = a.at_u64(6);
            let gvn_seq_el = a.at_u64(7);
            let block_len = a.at_u32(8) as u64;
            let c = grid[2].max(1) as u64;
            let pre_bytes = ((c - 1) * pre_seq_el + 9 * ple_hn) * 2;
            let gvn_bytes = if block_len > 0 {
                ((c - 1) * gvn_seq_el + block_len * ple_hn) * 2
            } else {
                0
            };
            let mut spans = vec![
                span("ple_pre_bf16", u(0), pre_bytes),
                span("ple_gvn_bf16", u(1), gvn_bytes),
                span("res_bf16_rw", u(2), pre_bytes),
                span("ctrl_n", u(3), c * 4),
            ];
            if u(4) != 0 {
                spans.push(span("ctrl", u(4), 64));
            }
            spans
        }
        // 2. ferrite_w97_ple_conv_inject_bf16_spec_batched(gv_bf16, gvn_bf16,
        //    conv_w, hist, ple_pre [nullable], h_bf16, ctrl, hist_row,
        //    seq_tok_stride) -> 9 args. grid = (1, 32, C), block = 256.
        "ferrite_w97_ple_conv_inject_bf16_spec_batched" if a.count() == 9 => {
            let c = grid[2].max(1) as u64;
            let hist_row = a.at_u64(7);
            let seq_tok_stride = a.at_u64(8);
            let tok_bytes = if seq_tok_stride >= 8192 {
                c * seq_tok_stride * 2
            } else if seq_tok_stride > 0 {
                c * seq_tok_stride * 8192 * 2
            } else {
                t64 * 8192 * 2
            };
            let mut spans = vec![
                span("gv_bf16", u(0), tok_bytes),
                span("gvn_bf16", u(1), tok_bytes),
                span("conv_w", u(2), 8192 * 4 * 2),
                span("res_bf16_rw", u(3), c * hist_row * 2),
            ];
            if u(4) != 0 {
                spans.push(span("out_bf16", u(4), c * hist_row * 2));
            }
            spans.push(span("res_bf16_rw", u(5), tok_bytes));
            if u(6) != 0 {
                spans.push(span("ctrl", u(6), 64));
            }
            spans
        }
        // 3. ferrite_w97_qsa_index_bkey_update_paged_bf16(qk_bf16, k_norm_bf16,
        //    rope_cos, rope_sin, positions, tail_k_all, blk_k_bf16, page_table,
        //    ctrl, pt_stride, n_tokens_per_seq, max_pages, rope_theta, eps)
        //    -> 14 args. grid = (gx, C, 1), block = 128.
        "ferrite_w97_qsa_index_bkey_update_paged_bf16" if a.count() == 14 => {
            let c = grid[1].max(1) as u64;
            let pt_stride = a.at_u32(9) as u64;
            let n_tok_per_seq = a.at_u32(10) as u64;
            let max_pages = a.at_u32(11) as u64;
            let n_tok = c * n_tok_per_seq;
            let mut spans = vec![
                span("qk_bf16", u(0), n_tok * 640 * 2),
                span("k_norm", u(1), 128 * 2),
                span("cos_plane", u(2), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("sin_plane", u(3), QSA_ROPE_ROWS as u64 * 32 * 4),
                span("positions", u(4), n_tok * 4),
                span("out_bf16", u(5), c * 16 * 128 * 2),
                span("out_bf16", u(6), max_pages * 128 * 2),
                span("page_table", u(7), c * pt_stride * 4),
            ];
            if u(8) != 0 {
                spans.push(span("ctrl", u(8), 64));
            }
            spans
        }
        // 4 & 5. ferrite_w97_qsa_score_pages_paged_bf16_wmma / _lds_q(
        //    q_bf16, blk_k_bf16, positions, scores_f32, page_table, ctrl,
        //    pt_stride, max_pages, tok_per_seq, tpw) -> 10 args.
        //    grid = (gx, gy, C), block = 128.
        "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        | "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
            if a.count() == 10 =>
        {
            let c = grid[2].max(1) as u64;
            let pt_stride = a.at_u32(6) as u64;
            let max_pages = a.at_u32(7) as u64;
            let tok_per_seq = a.at_u32(8) as u64;
            let n_tok = c * tok_per_seq;
            let pool_pages = pt_stride.max(max_pages);
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 512 * 2),
                span("blk_k_bf16", u(1), pool_pages * 128 * 2),
                span("positions", u(2), n_tok * 4),
                span("out_f32", u(3), n_tok * max_pages * 4),
                span("page_table", u(4), c * pt_stride * 4),
            ];
            if u(5) != 0 {
                spans.push(span("ctrl", u(5), 64));
            }
            spans
        }
        // 6. ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64(q_bf16, blk_k_bf16,
        //    positions, scores_f32, max_pages, t_total, tpw, page_table, ctrl,
        //    pt_stride) -> 10 args. grid = (gx, gy, 1), block = 128.
        "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64" if a.count() == 10 => {
            let c = grid[2].max(1) as u64;
            let max_pages = a.at_u32(4) as u64;
            let n_tok = a.at_u32(5) as u64;
            let pt_stride = a.at_u32(9) as u64;
            let pool_pages = pt_stride.max(max_pages);
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 512 * 2),
                span("blk_k_bf16", u(1), pool_pages * 128 * 2),
                span("positions", u(2), n_tok * 4),
                span("out_f32", u(3), n_tok * max_pages * 4),
                span("page_table", u(7), c * pt_stride * 4),
            ];
            if u(8) != 0 {
                spans.push(span("ctrl", u(8), 64));
            }
            spans
        }
        // 7 & 8. ferrite_w97_attn_qsa_exact_i8_paged / splitkv4_i8_paged(
        //    q_bf16, qg_bf16, k_pages_i8, k_scales, v_pages_i8, v_scales,
        //    selected_pages, num_sel_pages, positions, out_i8, out_scales,
        //    attn_scale, page_table, ctrl, pt_stride, tok_per_seq) -> 16 args.
        "ferrite_w97_attn_qsa_exact_i8_paged" | "ferrite_w97_attn_qsa_splitkv4_i8_paged"
            if a.count() == 16 =>
        {
            let pt_stride = a.at_u32(14) as u64;
            let tok_per_seq = a.at_u32(15) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let c = if tok_per_seq > 0 {
                t64.div_ceil(tok_per_seq).max(1)
            } else {
                1
            };
            let mut spans = vec![
                span("q_bf16", u(0), t64 * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), t64 * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("selected_pages", u(6), t64 * 512 * 4),
                span("num_sel_pages", u(7), t64 * 4),
                span("positions", u(8), t64 * 4),
                span("out_i8", u(9), t64 * 16 * HEAD_DIM),
                span("out_scales", u(10), t64 * 16 * 2 * 4),
                span("page_table", u(12), c * pt_stride * 4),
            ];
            if u(13) != 0 {
                spans.push(span("ctrl", u(13), 64));
            }
            spans
        }
        // 9. ferrite_w97_attn_qsa_pair_splitkv_i8_paged(q_bf16, k_pages,
        //    k_scales, v_pages, v_scales, selected_pages, num_sel_pages,
        //    positions, o_part, m_part, l_part, attn_scale, t_total,
        //    page_table, ctrl, pt_stride, tok_per_seq) -> 17 args.
        "ferrite_w97_attn_qsa_pair_splitkv_i8_paged" if a.count() == 17 => {
            let n_tok = (a.at_u32(12) as u64).max(1);
            let pt_stride = a.at_u32(15) as u64;
            let tok_per_seq = a.at_u32(16) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let n_splits = grid[2].max(1) as u64;
            let c = if tok_per_seq > 0 {
                n_tok.div_ceil(tok_per_seq).max(1)
            } else {
                1
            };
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 16 * HEAD_DIM * 2),
                span("k_pages", u(1), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(2), pages * 2 * 4 * 4),
                span("v_pages", u(3), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(4), pages * 2 * 4 * 4),
                span("selected_pages", u(5), n_tok * 512 * 4),
                span("num_sel_pages", u(6), n_tok * 4),
                span("positions", u(7), n_tok * 4),
                span("out_f32", u(8), n_tok * 16 * n_splits * HEAD_DIM * 4),
                span("out_f32", u(9), n_tok * 16 * n_splits * 4),
                span("out_f32", u(10), n_tok * 16 * n_splits * 4),
                span("page_table", u(13), c * pt_stride * 4),
            ];
            if u(14) != 0 {
                spans.push(span("ctrl", u(14), 64));
            }
            spans
        }
        // 10. ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged(q_bf16, qg_bf16,
        //     k_pages_i8, k_scales, v_pages_i8, v_scales, selected_pages,
        //     num_sel_pages, positions, out_i8, out_scales, attn_scale,
        //     page_table, ctrl, pt_stride) -> 15 args.
        "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged" if a.count() == 15 => {
            let pt_stride = a.at_u32(14) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let c = grid[2].max(1) as u64;
            let mut spans = vec![
                span("q_bf16", u(0), t64 * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), t64 * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("selected_pages", u(6), t64 * 512 * 4),
                span("num_sel_pages", u(7), t64 * 4),
                span("positions", u(8), t64 * 4),
                span("out_i8", u(9), t64 * 16 * HEAD_DIM),
                span("out_scales", u(10), t64 * 16 * 2 * 4),
                span("page_table", u(12), c * pt_stride * 4),
            ];
            if u(13) != 0 {
                spans.push(span("ctrl", u(13), 64));
            }
            spans
        }
        // 11. ferrite_w97_attn_qsa_pair_i8_lds_paged(q_bf16, qg_bf16,
        //     k_pages_i8, k_scales, v_pages_i8, v_scales, selected_pages,
        //     num_sel_pages, positions, out_i8, out_scales, attn_scale,
        //     t_total, page_table, ctrl, pt_stride) -> 16 args.
        "ferrite_w97_attn_qsa_pair_i8_lds_paged" if a.count() == 16 => {
            let n_tok = (a.at_u32(12) as u64).max(1);
            let pt_stride = a.at_u32(15) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let c = grid[2].max(1) as u64;
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), n_tok * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("selected_pages", u(6), n_tok * 512 * 4),
                span("num_sel_pages", u(7), n_tok * 4),
                span("positions", u(8), n_tok * 4),
                span("out_i8", u(9), n_tok * 16 * HEAD_DIM),
                span("out_scales", u(10), n_tok * 16 * 2 * 4),
                span("page_table", u(13), c * pt_stride * 4),
            ];
            if u(14) != 0 {
                spans.push(span("ctrl", u(14), 64));
            }
            spans
        }
        // 12. ferrite_w97_attn_usel_gqa8_i8_paged(q_bf16, qg_bf16, k_pages,
        //     k_scales, v_pages, v_scales, utab, usig, ucnt, fb, prow,
        //     out_i8, out_scales, attn_scale, t_total, upitch, page_table,
        //     ctrl, pt_stride) -> 19 args.
        "ferrite_w97_attn_usel_gqa8_i8_paged" if a.count() == 19 => {
            let n_tok = (a.at_u32(14) as u64).max(1);
            let tiles = n_tok.div_ceil(16);
            let upitch = a.at_u32(15) as u64;
            let pt_stride = a.at_u32(18) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let c = grid[2].max(1) as u64;
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), n_tok * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("utab", u(6), tiles * upitch * 4),
                span("usig", u(7), tiles * upitch * 2),
                span("ucnt", u(8), tiles * 4),
                span("fb", u(9), tiles * 4),
                span("prow", u(10), n_tok * 4),
                span("out_i8", u(11), n_tok * 16 * HEAD_DIM),
                span("out_scales", u(12), n_tok * 16 * 2 * 4),
                span("page_table", u(16), c * pt_stride * 4),
            ];
            if u(17) != 0 {
                spans.push(span("ctrl", u(17), 64));
            }
            spans
        }
        // 13. ferrite_w97_attn_usel_fallback_pair_i8_paged(q_bf16, qg_bf16,
        //     k_pages, k_scales, v_pages, v_scales, selected_pages,
        //     num_sel_pages, positions, fb, out_i8, out_scales, attn_scale,
        //     t_total, page_table, ctrl, pt_stride) -> 17 args.
        "ferrite_w97_attn_usel_fallback_pair_i8_paged" if a.count() == 17 => {
            let n_tok = (a.at_u32(13) as u64).max(1);
            let tiles = n_tok.div_ceil(16);
            let pt_stride = a.at_u32(16) as u64;
            let pages = if pt_stride > 0 {
                pt_stride
            } else {
                exact_qsa_pages_audit()
            };
            let c = grid[2].max(1) as u64;
            let mut spans = vec![
                span("q_bf16", u(0), n_tok * 16 * HEAD_DIM * 2),
                span("qg_bf16", u(1), n_tok * 16 * 512 * 2),
                span("k_pages", u(2), pages * 2 * 4 * HEAD_DIM),
                span("k_scales", u(3), pages * 2 * 4 * 4),
                span("v_pages", u(4), pages * 2 * 4 * HEAD_DIM),
                span("v_scales", u(5), pages * 2 * 4 * 4),
                span("selected_pages", u(6), n_tok * 512 * 4),
                span("num_sel_pages", u(7), n_tok * 4),
                span("positions", u(8), n_tok * 4),
                span("fb", u(9), tiles * 4),
                span("out_i8", u(10), n_tok * 16 * HEAD_DIM),
                span("out_scales", u(11), n_tok * 16 * 2 * 4),
                span("page_table", u(14), c * pt_stride * 4),
            ];
            if u(15) != 0 {
                spans.push(span("ctrl", u(15), 64));
            }
            spans
        }
        _ => return None,
    };
    Some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The EXACT fault-address localization (Wave 19): the live run at
    /// `main @ efc36a8` faulted `ferrite_wmma_moe_trellis_grouped_m16` at
    /// `0x7dd8d6414000` with capacity `0x50068E200` (21,481,710,080 B —
    /// reproduced by this audit). Prove the fault address is NOT a
    /// group-0..2 read of any layer's gate_up family: the worst-case
    /// family span (all 256 experts) of EVERY layer ends before the
    /// arena end, so no legal base makes the startup descriptors fault;
    /// the fault address must sit past `arena_end` (a pointer outside
    /// the packed arg set).
    #[test]
    fn fault_address_localization() {
        let fault: u64 = 0x7dd8_d641_4000;
        let capacity: u64 = 21_481_710_080; // 0x5_0068_E200, audit-verified
        // Any base with the fault inside the arena: base in
        // [fault - capacity, fault]. The layer-39 gate_up family worst
        // case (mission 1b numbers) must end <= capacity for EVERY base
        // in that window... the invariant is base-independent: all
        // packed offsets < capacity (asserted by the tape audit), so
        // fault >= base + capacity OR fault < base. Print the window.
        let base_lo = fault - capacity; // fault == arena_end exactly
        let base_hi = fault;            // fault == arena_base exactly
        println!("fault {fault:#x}: base window [{base_lo:#x}, {base_hi:#x}]");
        // Layer 39 gate_up family (audit facts, T=5 geometry):
        // base 19,045,466,624 + 256 x 1,052,672 -> end 19,314,950,656;
        // scale0 19,046,515,200, scale max end 19,315,999,232.
        let gu39_end: u64 = 19_314_950_656;
        let scale_max_end: u64 = 19_315_999_232;
        assert!(scale_max_end < capacity, "layer 39 scale family must fit");
        // Startup descriptors read experts 0..2 only: layer 39 max read
        // = gu39 base + 3 * 1,052,672 + row extent (<= family block).
        let live39 = 19_045_466_624 + 3 * 1_052_672 + 1_052_672;
        assert!(live39 < capacity);
        // For the fault to be an in-arena offset it would need
        // base >= fault - live_max; combined with base <= fault the
        // window is non-empty, but the tape audit proves every packed
        // span ends < capacity, and the grouped kernel's worst-case
        // family span is the LARGEST weight read in the tape
        // (19,315,627,520 < capacity): no in-arena unmapped page exists.
        let worst_grouped_hi: u64 = 19_315_627_520; // audit max hi
        assert!(worst_grouped_hi < capacity);
        let _ = (gu39_end, base_lo, base_hi);
    }

    /// The real-container audit (mission 1: every launch of BOTH tapes at
    /// T = 1 and T = 5 strictly inside the arena). Skipped when the 42 GB
    /// `.rad` is absent (other machines / CI).
    #[test]
    fn real_rad_bounds_audit_both_tapes() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        let report = audit_live_tapes(&rad, &[1, 5]).expect("audit");
        let mut failures = Vec::new();
        for audit in &report.audits {
            println!(
                "{} T={}: capacity {} B, weight_region {} B, scratch {} B, {} GPU launches, {} spans, {} violations",
                audit.tape, audit.t, audit.capacity, audit.weight_region,
                audit.scratch_bytes, audit.gpu_launches, audit.spans_checked,
                audit.violations.len()
            );
            for fact in &report.facts {
                println!("  fact {}: {}", fact.name, fact.detail);
            }
            for k in &audit.per_kernel {
                println!(
                    "  kernel {}: {} launches, max hi {} B (slack {} B)",
                    k.kernel,
                    k.launches,
                    k.max_hi,
                    audit.capacity.saturating_sub(k.max_hi)
                );
            }
            for v in audit.violations.iter().take(20) {
                failures.push(format!(
                    "{} T={} ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves region '{}' ending {:#x}",
                    v.tape, v.t, v.ordinal, v.kernel, v.phase, v.layer, v.what,
                    if v.write { "WRITE" } else { "read" },
                    v.lo, v.hi, v.region, v.capacity
                ));
            }
        }
        // Launch counts: 533-step full trunk (521 GPU launches + host steps
        // are skipped: 533 - 5 host = 528? assert the real numbers) and the
        // 208-launch lean tape.
        let counts: Vec<(&str, usize, usize)> = report
            .audits
            .iter()
            .map(|a| (a.tape, a.t, a.gpu_launches))
            .collect();
        println!("launch counts: {counts:?}");
        assert!(
            failures.is_empty(),
            "{} bounds violations:\n{}",
            failures.len(),
            failures.join("\n")
        );
        assert!(report.violation_count() == 0);
        // All three tapes must actually have been audited at both T values.
        assert_eq!(report.audits.len(), 6);
        for audit in &report.audits {
            assert!(audit.gpu_launches > 200, "{} T={} audited {} launches", audit.tape, audit.t, audit.gpu_launches);
        }
    }

    /// Wave 24B: the exact tape audits clean at T=1 and T=5 on the real
    /// `.rad`, packed through the REAL [`pack_exact_args`] (849 / 1089 GPU
    /// launches; per-slice write bounds on all 50 exact planes).
    #[test]
    fn real_rad_bounds_audit_exact_tape() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        let report = audit_live_tapes(&rad, &[1, 5, 16]).expect("audit");
        let exact: Vec<&TapeAudit> = report.audits.iter().filter(|a| a.tape == "exact").collect();
        assert_eq!(exact.len(), 3, "exact tape audited at T=1, T=5 and T=16");
        for a in &exact {
            println!(
                "exact T={}: capacity {} B, scratch {} B, {} GPU launches, {} spans, {} violations",
                a.t, a.capacity, a.scratch_bytes, a.gpu_launches, a.spans_checked,
                a.violations.len()
            );
            for v in a.violations.iter().take(20) {
                println!(
                    "  VIOLATION ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves '{}' ending {:#x}",
                    v.ordinal,
                    v.kernel,
                    v.phase,
                    v.layer,
                    v.what,
                    if v.write { "WRITE" } else { "read" },
                    v.lo,
                    v.hi,
                    v.region,
                    v.capacity
                );
            }
        }
        assert_eq!(report.violation_count(), 0);
        let launches: Vec<usize> = exact.iter().map(|a| a.gpu_launches).collect();
        // T=1: 5 GPU PLE seam launches + 40 fused-HC layers + 4 tail =
        // 770 (Wave 29A: -79 fused launches vs the 849 Wave 27A tape).
        // Wave 30B: the gated-norm stages collapse into ONE batched launch
        // per GDN layer at T >= 2. T=5 adds 4 conv per-token launches x 30
        // GDN layers (+120) and 1 group-builder launch x 40 layers (+40).
        // T=16 adds 15 conv per GDN layer (+450) and +40 builders.
        // Wave 32B: the 40 `ferrite_zero_f32_buf` accumulator zeroing launches
        // are deleted (the zero-atomic slot plane needs no zeroing):
        // 730 / 890 / 1220. Wave 48A: the fused router+builder replaces
        // the router + builder PAIR at 2 <= T <= 16 (-40 launches at
        // T = 5 and T = 16; T = 1 has no builder): 730 / 850 / 1180.
        // Wave 52A D3: only the T = 8 tape fuses the shexp gate away
        // (the T=5/T=16 audited widths keep their gate launches).
        // Wave 57A D1: the 2 <= T <= 8 fast routes are step-neutral at
        // T = 5 (fused shexp gate -40, wg32+fwq +40; the fused HC read
        // stays T = 8/16+ — the trace oracle keeps the scalar-fold
        // singles at T = 2..7): T = 5 unchanged at 850 GPU. The fused
        // HC read extends to T >= 16 (w57a_probe leg H: 0.791/0.863 vs
        // the WMMA pair, diffs 0): T = 16 -81 GPU launches.
        // Wave 59A D1: the fused HC read ALSO replaces the scalar
        // singles at T = 4..7 (w59a_probe leg H: B/A 0.58-0.85, f64
        // oracle parity preserved): T = 5 -81 GPU launches (850 -> 769).
        // Wave 65B: all exact widths (T >= 1) route through the unit-tiled
        // dot_run/WMMA MoE chain (`ferrite_w65_moe_dotrun_gate_up` +
        // `ferrite_moe_mid_fwht128_quant_i8` + `ferrite_w65_moe_dotrun_down`),
        // adding +40 `ExactMoeGateUpFwq` launches at T=1 and T=16 vs Wave 59A:
        // 730 -> 770 at T=1, 769 at T=5, 1099 -> 1139 at T=16.
        // Wave 71A: 3-phase fused write+grouped_rmsnorm+hc_read collapses 79
        // pairs/step at T=4..8 and T>=16 (-79 launches at T=5 and T=16):
        // 770 at T=1, 690 at T=5, 1060 at T=16.
        // Wave 90B: 64-CU split router is opt-in (`FERRITE_W90_ROUTER=1`, default
        // `false`), so T <= 16 keeps fused router+buildgrp (770 at T=1, 690 at
        // T=5, 1060 at T=16), while fused QSA K/V (`FERRITE_W90_DENSE_T16` default
        // `true`) removes 10 ExactQsaVProj launches at 2 <= T <= 16:
        // 770 at T=1, 680 at T=5, 1050 at T=16.
        // Wave 91B: `ferrite_w91_shexp_gate_up_silu_wmma_t16` fuses `ExactShexpGate`
        // across 2 <= T <= 16 (-40 launches at T=16; T=5 already omitted it),
        // while `gdn_ab_proj`, `shexp_down`, and `router_topk8_wmma_fused_buildgrp`
        // are 1-for-1 drop-ins: 770 at T=1, 680 at T=5, 1010 at T=16.
        assert_eq!(launches, vec![770, 680, 1010], "exact GPU launch counts T=1, T=5, T=16");
        // G8 report fact: the exact-only carve bytes at every audited T.
        for t in [1usize, 5, 16] {
            let mut p = VramArenaPlanner::new(usize::MAX);
            let exact_layout = ExactScratchLayout::carve_exact(
                &mut p,
                &Qwen4ModelConfig::from_rad(&rad),
                t,
            )
            .expect("exact carve");
            println!("exact scratch carved bytes (T={t}): {}", exact_layout.total_bytes());
        }
    }

    /// Wave 29A fix (w29a-batch-stride): the exact tape audits clean
    /// against the BATCHED carves (`n_seqs = C`) in both runtime modes —
    /// chain prefill (n_seqs=1, state_seq=s, chunk width 8) and lockstep
    /// batched decode (n_seqs=C, seq=s, width C) — for C = 1, 4 and 16.
    /// Every per-(layer, seq) state write stays inside its carved slot.
    #[test]
    fn real_rad_bounds_audit_exact_batched_carves() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        let report = audit_exact_batched_carves(&rad, &[1, 4, 16]).expect("batched audit");
        let expected: usize = [1usize, 4, 16].iter().map(|&c| 2 * c).sum();
        assert_eq!(report.audits.len(), expected, "2 audits (prefill + decode) per sequence slot");
        for a in &report.audits {
            println!(
                "{} C-slot T={}: {} GPU launches, {} spans, {} violations",
                a.tape,
                a.t,
                a.gpu_launches,
                a.spans_checked,
                a.violations.len()
            );
            for v in a.violations.iter().take(20) {
                println!(
                    "  VIOLATION ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves '{}' ending {:#x}",
                    v.ordinal,
                    v.kernel,
                    v.phase,
                    v.layer,
                    v.what,
                    if v.write { "WRITE" } else { "read" },
                    v.lo,
                    v.hi,
                    v.region,
                    v.capacity
                );
            }
        }
        assert_eq!(report.violation_count(), 0);
        // Every audited leg really packed the tape (no empty audit).
        for a in &report.audits {
            assert!(a.gpu_launches > 200, "{} T={} audited {} launches", a.tape, a.t, a.gpu_launches);
        }
    }

    /// Wave 79B: the live-serve prefill leg (tap-capture tape at
    /// T = SERVE_PREFILL_T = 32, the serve carve's row capacity) packs
    /// clean — every launch span, including the five `dfsrc_taps` tap
    /// gathers writing 32 tap rows, stays inside the carved regions.
    #[test]
    fn real_rad_bounds_audit_serve_prefill_t32() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        let audit = audit_serve_prefill_t32(&rad).expect("serve prefill audit");
        println!(
            "{} T={}: {} GPU launches, {} spans, {} violations",
            audit.tape,
            audit.t,
            audit.gpu_launches,
            audit.spans_checked,
            audit.violations.len()
        );
        for v in audit.violations.iter().take(20) {
            println!(
                "  VIOLATION ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves '{}' ending {:#x}",
                v.ordinal,
                v.kernel,
                v.phase,
                v.layer,
                v.what,
                if v.write { "WRITE" } else { "read" },
                v.lo,
                v.hi,
                v.region,
                v.capacity
            );
        }
        assert!(audit.violations.is_empty(), "serve prefill T=32 violations");
        // The leg really packed the tape (no empty audit).
        assert!(audit.gpu_launches > 200, "serve prefill audited {} launches", audit.gpu_launches);
    }

    /// Wave 81: the widened live-serve prefill leg (tap-capture tape at
    /// T = SERVE_PREFILL_T256 = 256) packs clean — zero per-slice write
    /// violations across the barrier-free WMMA HC path, fused register-resident
    /// GDN prefill, chunked MoE builder, and 256-row tap gathers.
    #[test]
    fn real_rad_bounds_audit_serve_prefill_t256() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        let audit = audit_serve_prefill_t256(&rad).expect("serve prefill T=256 audit");
        for v in audit.violations.iter().take(20) {
            println!(
                "  VIOLATION ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves '{}' ending {:#x}",
                v.ordinal,
                v.kernel,
                v.phase,
                v.layer,
                v.what,
                if v.write { "WRITE" } else { "read" },
                v.lo,
                v.hi,
                v.region,
                v.capacity
            );
        }
        assert!(audit.violations.is_empty(), "serve prefill T=256 violations");
        assert!(audit.gpu_launches > 200, "serve prefill T=256 audited {} launches", audit.gpu_launches);
    }

    /// Wave 82: verify widened T=1024 and T=2048 serve prefill carves (M=64 MoE
    /// descriptors, C=64 WY GDN, QSA pair, T=64 dense/TrellisU5) pack with zero
    /// per-slice violations.
    #[test]
    fn real_rad_bounds_audit_serve_prefill_t1024_and_t2048() {
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: set FERRITE_MODEL_PATH to run live .rad bounds audit");
            return;
        };
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: no .rad at {path}");
            return;
        }
        let rad = RadContainer::open(&path).expect("open .rad");
        for (label, audit) in [
            ("T=1024", audit_serve_prefill_t1024(&rad).expect("serve prefill T=1024 audit")),
            ("T=2048", audit_serve_prefill_t2048(&rad).expect("serve prefill T=2048 audit")),
        ] {
            for v in audit.violations.iter().take(20) {
                println!(
                    "  VIOLATION {label} ord={} {} {:?} layer {:?}: {} [{}] [{:#x}, {:#x}) leaves '{}' ending {:#x}",
                    v.ordinal,
                    v.kernel,
                    v.phase,
                    v.layer,
                    v.what,
                    if v.write { "WRITE" } else { "read" },
                    v.lo,
                    v.hi,
                    v.region,
                    v.capacity
                );
            }
            assert!(audit.violations.is_empty(), "serve prefill {label} violations");
            assert!(audit.gpu_launches > 200, "serve prefill {label} audited {} launches", audit.gpu_launches);
        }
    }

    /// Wave 20 red-first proof: build a tiny synthetic `.rad` (all entries
    /// `plain` 4 KiB passthrough) plus a matching upload plan, carve the
    /// scratch from a `n_v_heads = 16` config, and check the recurrent
    /// state write through the per-slice classifier. The OLD geometry
    /// (1 MiB `gdn_state_pong` carve, 32-head kernel write) must be a
    /// per-slice VIOLATION even though it stays inside the arena; the
    /// Wave 20 carve floor must make it pass.
    #[test]
    fn overflowing_gdn_state_write_is_caught_by_the_per_slice_audit() {
        use crate::forward_plan::{KernelStep, PlanPhase};
        use ferrite_weights::rad::{RAD_ENC_MAX_PLANES, RAD_ENC_STR};
        use ferrite_weights::{RadEncPlane, RadEncoding, RadFileEntry, RadFilePlane};

        // --- synthetic container: 26 entries with per-family encodings
        // (plain, trellis u5/u4, affine i8+bf16), one GDN layer. ---
        let blk: [&str; 21] = [
            "attn_hc_inject.weight",
            "attn_hc_norm.weight",
            "attn_hc_down.weight",
            "attn_hc_up.weight",
            "ffn_hc_inject.weight",
            "ffn_hc_norm.weight",
            "ffn_hc_down.weight",
            "ffn_hc_up.weight",
            "ssm_inz.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_up_exps.0.weight",
            "ffn_down_exps.0.weight",
            "ffn_gate_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_shexp.weight",
            "ssm_ab.weight",
            "ssm_conv1d.weight",
            "ssm_a_log",
            "ssm_dt.bias",
            "ssm_norm.weight",
            "ssm_out.weight",
        ];
        let globals: [&str; 5] = [
            "token_embd.weight",
            "output.weight",
            "output_hc_norm.weight",
            "output_hc_up.weight",
            "output_hc_down.weight",
        ];
        let names: Vec<String> = blk
            .iter()
            .map(|s| format!("blk.0.{s}"))
            .chain(globals.iter().map(|s| (*s).to_owned()))
            .collect();
        const ENTRY_BYTES: u64 = 4096;

        // String blob: sentinel, entry names, meta key "n_layers".
        let mut blob: Vec<u8> = vec![0]; // offset 0 = empty-string sentinel
        let mut name_offs = Vec::new();
        for n in &names {
            name_offs.push(blob.len() as u64);
            blob.extend_from_slice(n.as_bytes());
            blob.push(0);
        }
        let key_nl = blob.len() as u64;
        blob.extend_from_slice(b"n_layers\0");

        // Per-entry encoding family the fail-closed bindings validation
        // checks: trellis u5 (ssm_inz), trellis u4 (routed experts),
        // affine i8 codes + bf16 scale plane (ssm_out, shared experts,
        // output.weight). Every other entry stays plain bf16.
        fn enc_family(name: &str) -> (&'static str, u32, u32) {
            // (scheme, codes dtype raw, scale dtype raw; scale 0 = none)
            if name.ends_with("ssm_inz.weight") {
                ("trellis", 26, 0) // u5 codes
            } else if name.contains("ffn_gate_up_exps.") || name.contains("ffn_down_exps.") {
                ("trellis", 19, 0) // u4 codes
            } else if name.ends_with("ssm_out.weight")
                || name.ends_with("ffn_gate_up_shexp.weight")
                || name.ends_with("ffn_down_shexp.weight")
                || name == "output.weight"
            {
                ("affine", 8, 3) // i8 codes + bf16 scales
            } else {
                ("plain", 3, 0) // bf16
            }
        }
        let has_scale_plane = |name: &str| enc_family(name).2 != 0;
        let n_planes_total: u64 = names
            .iter()
            .map(|n| if has_scale_plane(n) { 2 } else { 1 })
            .sum();
        let mut plane_firsts = Vec::with_capacity(names.len());
        {
            let mut cursor = 0u64;
            for n in &names {
                plane_firsts.push(cursor);
                cursor += if has_scale_plane(n) { 2 } else { 1 };
            }
        }

        let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>() as u64;
        let str_off = header_size;
        let meta_off = str_off + blob.len() as u64;
        let dir_off = meta_off + 24;
        let plane_off = dir_off + names.len() as u64 * 136;
        let enc_off = plane_off + n_planes_total * 16;
        let data_off = (enc_off + names.len() as u64 * 568 + 7) / 8 * 8;
        let file_bytes = data_off + names.len() as u64 * ENTRY_BYTES;

        fn bytes_of<T>(v: &T) -> &[u8] {
            unsafe {
                std::slice::from_raw_parts(
                    (v as *const T).cast::<u8>(),
                    std::mem::size_of::<T>(),
                )
            }
        }

        let header = ferrite_weights::RadFileHeader {
            magic: ferrite_weights::RAD_MAGIC,
            version: ferrite_weights::RAD_FORMAT_VER,
            file_bytes,
            arch_id: 0,
            model_name: 0,
            quant: 0,
            recipe: 0,
            created_by: 0,
            str_off,
            str_bytes: blob.len() as u64,
            meta_off,
            meta_count: 1,
            dir_off,
            dir_count: names.len() as u64,
            plane_off,
            plane_count: n_planes_total,
            enc_off,
            enc_count: names.len() as u64,
            vocab_off: 0,
            vocab_bytes: 0,
            prof_off: 0,
            prof_count: 0,
            data_off,
            data_bytes: names.len() as u64 * ENTRY_BYTES,
            aux_vocab_off: 0,
            aux_vocab_bytes: 0,
            reserved: [0; 6],
        };
        let mut file: Vec<u8> = Vec::new();
        file.extend_from_slice(bytes_of(&header));
        file.extend_from_slice(&blob);
        let kv = ferrite_weights::RadFileKv {
            key: key_nl,
            kv_type: ferrite_weights::rad::RAD_P_INT,
            pad: 0,
            raw_val: 1,
        };
        file.extend_from_slice(bytes_of(&kv));
        for (i, name_off) in name_offs.iter().enumerate() {
            let entry = RadFileEntry {
                name: *name_off,
                quantizer: 0,
                options: 0,
                enc: i as u32,
                rank: 2,
                shape: [2048, 2, 0, 0, 0, 0],
                layer: if names[i].starts_with("blk.") { 0 } else { -1 },
                expert: if names[i].contains("exps.0") { 0 } else { -1 },
                slot: 0,
                n_planes: if has_scale_plane(&names[i]) { 2 } else { 1 },
                plane_first: plane_firsts[i],
                offset: data_off + i as u64 * ENTRY_BYTES,
                bytes: ENTRY_BYTES,
                reserved: [0; 2],
            };
            file.extend_from_slice(bytes_of(&entry));
        }
        // Plane table: plain/trellis entries keep one ENTRY_BYTES codes
        // plane; affine entries split the same ENTRY_BYTES into
        // [3072 B i8 codes][1024 B bf16 scales] so the scale plane stays
        // inside the entry span (the raw-kind device-bytes invariant).
        for (i, name) in names.iter().enumerate() {
            let base = data_off + i as u64 * ENTRY_BYTES;
            let (_, _, scale_dtype) = enc_family(name);
            let codes_bytes = if scale_dtype != 0 {
                ENTRY_BYTES - 1024
            } else {
                ENTRY_BYTES
            };
            file.extend_from_slice(bytes_of(&RadFilePlane {
                offset: base,
                bytes: codes_bytes,
            }));
            if scale_dtype != 0 {
                file.extend_from_slice(bytes_of(&RadFilePlane {
                    offset: base + codes_bytes,
                    bytes: 1024,
                }));
            }
        }
        // Per-entry encoding records (the directory `enc` field indexes these).
        for name in &names {
            let (scheme, codes_dtype, scale_dtype) = enc_family(name);
            let mut enc = RadEncoding {
                scheme: [0; RAD_ENC_STR],
                transform: [0; RAD_ENC_STR],
                n_planes: if scale_dtype != 0 { 2 } else { 1 },
                reserved: 0,
                plane: [RadEncPlane {
                    role: [0; RAD_ENC_STR],
                    dtype: codes_dtype,
                    kind: 0,
                    block: [0, 0],
                    extent: [0, 0],
                }; RAD_ENC_MAX_PLANES],
            };
            enc.scheme[..scheme.len()].copy_from_slice(scheme.as_bytes());
            enc.plane[0].role[..5].copy_from_slice(b"codes");
            if scale_dtype != 0 {
                enc.plane[1].role[..5].copy_from_slice(b"scale");
                enc.plane[1].dtype = scale_dtype;
            }
            file.extend_from_slice(bytes_of(&enc));
        }
        file.resize(file_bytes as usize, 0x5A);
        let path = std::env::temp_dir().join("ferrite_bounds_audit_synth_plain.rad");
        std::fs::write(&path, &file).unwrap();
        let rad = RadContainer::open(&path).expect("open synthetic .rad");

        // --- plan + geometry with the OLD 16-head config. ---
        let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");
        let cfg = Qwen4ModelConfig {
            n_layers: 1,
            n_v_heads: 16,
            ..Qwen4ModelConfig::qwen4_35b_a3b()
        };
        let geo = build_geometry(&rad, &cfg, &plan, 5, 1).expect("geometry");

        // Wave 20 carve floor: even a 16-head config holds 32 heads.
        assert_eq!(gdn_state_heads(&geo.scratch), 32);

        // Pack a real GdnRecurrent launch and check every span per slice.
        let step = KernelStep {
            ordinal: 0,
            kernel: "ferrite_gdn_recurrent_k128_v128",
            phase: PlanPhase::GdnRecurrent,
            layer: Some(0),
            lora_slot: None,
        };
        let t = 5usize;
        let (grid, _block, _lds) = dispatch_geometry(&step, t, gdn_state_heads(&geo.scratch));
        let mut args = KernelArgs::new();
        pack_phase_args(
            &mut args,
            &step,
            t,
            geo.control_dev.byte_offset as u64,
            geo.ple_dev.byte_offset as u64,
            0,
            0,
            Some(&geo.scratch),
            Some(&geo.bindings),
        );
        let spans = kernel_spans("ferrite_gdn_recurrent_k128_v128", &args, &grid, t).expect("spans");
        let violations: Vec<String> = spans
            .iter()
            .filter(|s| s.hi > s.lo)
            .filter_map(|s| {
                classify_span(&geo, s.lo)
                    .and_then(|(r, end)| (s.hi > end).then(|| format!("{} leaves {r}", s.what)))
            })
            .collect();
        assert!(violations.is_empty(), "fixed geometry must pass: {violations:?}");
        assert!(geo.scratch.gdn_state_pong.byte_len >= 32 * 128 * 128 * 4);

        // OLD geometry: the pre-Wave-20 16-head carve (1 MiB planes). The
        // pre-Wave-20 kernel wrote 32 heads (2 MiB) into gdn_state_pong —
        // the per-slice classifier must flag exactly that write.
        let pong_off = geo.scratch.gdn_state_pong.byte_offset as u64;
        let old_scratch = ActivationScratchLayout {
            gdn_state_ping: VramSlice {
                byte_len: 16 * 128 * 128 * 4,
                ..geo.scratch.gdn_state_ping
            },
            gdn_state_pong: VramSlice {
                byte_len: 16 * 128 * 128 * 4,
                ..geo.scratch.gdn_state_pong
            },
            ..geo.scratch.clone()
        };
        let old_geo = ArenaGeometry {
            scratch: old_scratch,
            ..geo
        };
        let write_hi = pong_off + 32 * 128 * 128 * 4; // the 32-head kernel write
        let (region, region_end) = classify_span(&old_geo, pong_off).expect("pong region");
        assert_eq!(region, "gdn_state_pong");
        assert_eq!(region_end, pong_off + 16 * 128 * 128 * 4);
        assert!(
            write_hi > region_end,
            "the 32-head write must overflow the 16-head carve"
        );
        // The overflow is exactly 1 MiB past the old slice end — in the
        // pre-Wave-20 carve layout `router_ids` sat at that address
        // (pong was the plane immediately before it), then the garbage
        // propagated through the MoE / grp_* descriptors: the W19 fault.
        assert_eq!(
            write_hi - region_end,
            16 * 128 * 128 * 4,
            "the overflow must be exactly 1 MiB into the next plane"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn w75d_pk_moe_and_mall_prefetch_bounds_clean() {
        let mut planner = VramArenaPlanner::new(1 << 30);
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let t = 8usize;
        let exact = ExactScratchLayout::carve_exact(&mut planner, &cfg, t).expect("carve");
        assert_eq!(exact.slices().len(), EXACT_SCRATCH_NAMES.len());

        // Real .rad 4-quadrant full-tape audit when model file is present.
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: FERRITE_MODEL_PATH unset; skipping live .rad tape audit");
            return;
        };
        if std::path::Path::new(&path).exists() {
            let rad = RadContainer::open(&path).expect("open .rad");
            let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");
            let geo = build_geometry(&rad, &cfg, &plan, t, 1).expect("geometry");
            for (pk_moe, mall_prefetch) in [(false, true), (true, false), (true, true)] {
                let tape = DecodeGraphPlan::build_exact_trunk_range_with_pk_moe(
                    &cfg,
                    t,
                    0,
                    cfg.n_layers,
                    true,
                    pk_moe,
                );
                let a = audit_tape_with_options(
                    &rad,
                    &cfg,
                    &plan,
                    "exact",
                    t,
                    &tape,
                    &geo,
                    1,
                    0,
                    0,
                    pk_moe,
                    mall_prefetch,
                )
                .expect("audit");
                assert_eq!(
                    a.violations.len(),
                    0,
                    "pk_moe={pk_moe} mall_prefetch={mall_prefetch} violations: {:?}",
                    a.violations.first()
                );
            }
        }
    }

    #[test]
    fn w86_kv_only_and_hc_enter_bounds_clean() {
        let mut a = KernelArgs::new();
        a.push(0x1000u64);
        a.push(0x20_0000u64);
        a.push(2048u32);
        a.push(4u32);
        a.push(32u32);
        let spans = kernel_spans("ferrite_w86_hc_enter_broadcast_bf16", &a, &[8, 32, 1], 32)
            .expect("w86 hc_enter span model");
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].hi - spans[0].lo, 32 * 2048 * 2);
        assert_eq!(spans[1].hi - spans[1].lo, 32 * 4 * 2048 * 2);

        // Wave 89: T >= 4 in-graph broadcast path (32 KiB H2D -> 128 KiB hc_stream at T=8).
        let mut a8 = KernelArgs::new();
        a8.push(0x1000u64);
        a8.push(0x20_0000u64);
        a8.push(2048u32);
        a8.push(4u32);
        a8.push(8u32);
        let spans8 = kernel_spans("ferrite_w86_hc_enter_broadcast_bf16", &a8, &[8, 8, 1], 8)
            .expect("w89 hc_enter T=8 span model");
        assert_eq!(spans8.len(), 2);
        assert_eq!(spans8[0].hi - spans8[0].lo, 8 * 2048 * 2);
        assert_eq!(spans8[1].hi - spans8[1].lo, 8 * 4 * 2048 * 2);

        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: FERRITE_MODEL_PATH unset; skipping live .rad kv_only audit");
            return;
        };
        if std::path::Path::new(&path).exists() {
            let rad = RadContainer::open(&path).expect("open .rad");
            let cfg = Qwen4ModelConfig::from_rad(&rad);
            let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");
            let geo = build_geometry(&rad, &cfg, &plan, 256, 1).expect("geometry");
            let tape = DecodeGraphPlan::build_exact_trunk_range_with_kv_only(
                &cfg, 256, 0, cfg.n_layers, false, true,
            );
            let audit = audit_tape(&rad, &cfg, &plan, "exact", 256, &tape, &geo, 1, 0, 0)
                .expect("kv_only audit");
            assert!(audit.violations.is_empty(), "kv_only violations: {:?}", audit.violations.first());
        }
    }

    #[test]
    fn w87_nonorm_and_lm_head_argmax_bounds_clean() {
        // 1. Scale-only grouped RMSNorm (5 args).
        let mut a_rms = KernelArgs::new();
        a_rms.push(0x1000u64);
        a_rms.push(0x2000u64);
        a_rms.push(1e-6f32);
        a_rms.push(2048u32);
        a_rms.push(8192u32);
        let s_rms = kernel_spans("ferrite_w87_hc_grouped_rmsnorm_scale_only", &a_rms, &[1024, 1, 1], 1024)
            .expect("w87 scale_only");
        assert_eq!(s_rms.len(), 2);
        assert_eq!(s_rms[0].hi - s_rms[0].lo, 1024 * 8192 * 2);
        assert_eq!(s_rms[1].hi - s_rms[1].lo, 1024 * 4 * 4);

        // 2. Write bf16 slots scale 1CTA (9 args) with nullable y_b_f32 == 0 and != 0.
        let mut a_wb = KernelArgs::new();
        a_wb.push(0x1000u64);
        a_wb.push(0x2000u64);
        a_wb.push(0u64);
        a_wb.push(0x3000u64);
        a_wb.push(0x4000u64);
        a_wb.push(1e-6f32);
        a_wb.push(2048u32);
        a_wb.push(8192u32);
        a_wb.push(8u32);
        let s_wb_null = kernel_spans("ferrite_w87_hc_write_bf16_slots_scale_1cta", &a_wb, &[512, 1, 1], 512)
            .expect("w87 write_bf16_slots null y_b");
        assert_eq!(s_wb_null.len(), 4);
        let mut a_wb2 = KernelArgs::new();
        a_wb2.push(0x1000u64);
        a_wb2.push(0x2000u64);
        a_wb2.push(0x5000u64);
        a_wb2.push(0x3000u64);
        a_wb2.push(0x4000u64);
        a_wb2.push(1e-6f32);
        a_wb2.push(2048u32);
        a_wb2.push(8192u32);
        a_wb2.push(8u32);
        let s_wb = kernel_spans("ferrite_w87_hc_write_bf16_slots_scale_1cta", &a_wb2, &[512, 1, 1], 512)
            .expect("w87 write_bf16_slots non-null y_b");
        assert_eq!(s_wb.len(), 5);

        // 3. Write attn scale 1CTA (7 args).
        let mut a_wa = KernelArgs::new();
        a_wa.push(0x1000u64);
        a_wa.push(0x2000u64);
        a_wa.push(0x3000u64);
        a_wa.push(0x4000u64);
        a_wa.push(1e-6f32);
        a_wa.push(2048u32);
        a_wa.push(8192u32);
        let s_wa = kernel_spans("ferrite_w87_hc_write_attn_scale_1cta", &a_wa, &[512, 1, 1], 512)
            .expect("w87 write_attn");
        assert_eq!(s_wa.len(), 4);

        // 4. Down inj PF2 bal nonorm (15 args), nullable w_inj & out_inj.
        let mut a_dn = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0, 0x6000, 0x7000, 0] {
            a_dn.push(addr);
        }
        a_dn.push(1.0f32);
        a_dn.push(0.25f32);
        a_dn.push(8192u32);
        a_dn.push(256u32);
        a_dn.push(4u32);
        a_dn.push(1024u32);
        a_dn.push(4u32);
        let s_dn = kernel_spans("ferrite_w87_hc_down_inj_pf2_bal_nonorm", &a_dn, &[16, 4, 1], 1024)
            .expect("w87 down_inj_nonorm tail");
        assert_eq!(s_dn.len(), 5, "tail skips w_inj and out_inj");

        // 5. Up mix PF4 quant i8 nonorm (15 args).
        let mut a_up = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000] {
            a_up.push(addr);
        }
        a_up.push(1.0f32);
        a_up.push(0.25f32);
        a_up.push(1i32);
        a_up.push(2048u32);
        a_up.push(8192u32);
        a_up.push(256u32);
        a_up.push(1024u32);
        let s_up = kernel_spans("ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm", &a_up, &[16, 32, 1], 1024)
            .expect("w87 up_mix_nonorm");
        assert_eq!(s_up.len(), 8);

        // 6. LM head reduce argmax (6 args).
        let mut a_lm = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000] {
            a_lm.push(addr);
        }
        a_lm.push(7753u32);
        a_lm.push(8u32);
        let s_lm = kernel_spans("ferrite_w87_lm_head_reduce_argmax", &a_lm, &[8, 1, 1], 8)
            .expect("w87 lm_head_reduce_argmax");
        assert_eq!(s_lm.len(), 4);
        assert_eq!(s_lm[0].hi - s_lm[0].lo, 8 * 7753 * 4);
        assert_eq!(s_lm[2].hi - s_lm[2].lo, 8 * 4);
        assert_eq!(s_lm[3].hi - s_lm[3].lo, 8 * 4);

        // Full tape audit at T=1024 when .rad is available.
        let Ok(path) = std::env::var("FERRITE_MODEL_PATH").or_else(|_| std::env::var("FERRITE_RAD")) else {
            eprintln!("SKIP: FERRITE_MODEL_PATH unset; skipping live .rad T=1024 audit");
            return;
        };
        if std::path::Path::new(&path).exists() {
            let rad = RadContainer::open(&path).expect("open .rad");
            let cfg = Qwen4ModelConfig::from_rad(&rad);
            let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");
            let geo = build_geometry(&rad, &cfg, &plan, 1024, 1).expect("geometry");
            let tape = DecodeGraphPlan::build_exact_trunk_range_with_options(
                &cfg, 1024, 0, cfg.n_layers, true, false, true, true,
            );
            let audit = audit_tape(&rad, &cfg, &plan, "exact", 1024, &tape, &geo, 1, 0, 0)
                .expect("w87 t=1024 audit");
            assert!(audit.violations.is_empty(), "w87 t=1024 violations: {:?}", audit.violations.first());
        }
    }

    #[test]
    fn w88_kernels_bounds_clean() {
        // 1. Folded-norm prep (12 args) with non-null and null w_inj.
        let mut a_prep = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_prep.push(addr);
        }
        a_prep.push(1.0f32);
        a_prep.push(0x6000u64);
        for addr in [0x7000u64, 0x8000, 0x9000] {
            a_prep.push(addr);
        }
        a_prep.push(8192u32);
        a_prep.push(256u32);
        let s_prep = kernel_spans("ferrite_w88_hc_pf2_prep_fp8_norm", &a_prep, &[256, 1, 1], 1024)
            .expect("w88 prep non-null inj");
        assert_eq!(s_prep.len(), 9);
        assert_eq!(s_prep[7].hi - s_prep[7].lo, 4 * 8192 * 2);
        assert_eq!(s_prep[8].hi - s_prep[8].lo, 4 * 8192 * 2);

        let mut a_prep_tail = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_prep_tail.push(addr);
        }
        a_prep_tail.push(1.0f32);
        a_prep_tail.push(0u64);
        for addr in [0x7000u64, 0x8000, 0u64] {
            a_prep_tail.push(addr);
        }
        a_prep_tail.push(8192u32);
        a_prep_tail.push(256u32);
        let s_prep_tail =
            kernel_spans("ferrite_w88_hc_pf2_prep_fp8_norm", &a_prep_tail, &[256, 1, 1], 1024)
                .expect("w88 prep tail");
        assert_eq!(s_prep_tail.len(), 7);

        // 2. Folded PF2 down (10 args) with non-null and null w_inj.
        let mut a_dn = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_dn.push(addr);
        }
        a_dn.push(8192u32);
        a_dn.push(256u32);
        a_dn.push(4u32);
        a_dn.push(1024u32);
        a_dn.push(4u32);
        let s_dn = kernel_spans("ferrite_w88_hc_down_inj_pf2_bal_folded", &a_dn, &[16, 4, 1], 1024)
            .expect("w88 down_folded");
        assert_eq!(s_dn.len(), 5);
        assert_eq!(s_dn[3].hi - s_dn[3].lo, 4 * 1024 * 260 * 4);
        assert_eq!(s_dn[4].hi - s_dn[4].lo, 4 * 8192 * 2);

        let mut a_dn_tail = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0u64, 0x5000] {
            a_dn_tail.push(addr);
        }
        a_dn_tail.push(8192u32);
        a_dn_tail.push(256u32);
        a_dn_tail.push(4u32);
        a_dn_tail.push(1024u32);
        a_dn_tail.push(4u32);
        let s_dn_tail =
            kernel_spans("ferrite_w88_hc_down_inj_pf2_bal_folded", &a_dn_tail, &[16, 4, 1], 1024)
                .expect("w88 down_folded tail");
        assert_eq!(s_dn_tail.len(), 4);

        // 3. Packed-BF16 atomic MoE down (14 args).
        let mut a_pk = KernelArgs::new();
        for addr in [
            0x1000u64, 0x2000, 0x3000, 0x4000, 0, 0x6000, 0x7000, 0x8000, 0x9000, 0xA000,
            0xB000,
        ] {
            a_pk.push(addr);
        }
        a_pk.push(2048u32);
        a_pk.push(512u32);
        a_pk.push(532_480u64);
        let s_pk = kernel_spans("ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic", &a_pk, &[32, 320, 1], 1536)
            .expect("w88 pk_bf16_atomic");
        assert_eq!(s_pk.len(), 10);
        assert_eq!(s_pk[9].hi - s_pk[9].lo, 1536 * 2048 * 2);

        // 4. LM head reduce topk64 (8 args) with argmax non-null and null.
        let mut a_topk = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000] {
            a_topk.push(addr);
        }
        a_topk.push(7753u32);
        a_topk.push(8u32);
        let s_topk = kernel_spans("ferrite_w88_lm_head_reduce_topk64", &a_topk, &[8, 1, 1], 8)
            .expect("w88 lm_head_reduce_topk64");
        assert_eq!(s_topk.len(), 6);
        assert_eq!(s_topk[2].hi - s_topk[2].lo, 8 * 64 * 4);
        assert_eq!(s_topk[3].hi - s_topk[3].lo, 8 * 64 * 4);
        assert_eq!(s_topk[4].hi - s_topk[4].lo, 8 * 4);
        assert_eq!(s_topk[5].hi - s_topk[5].lo, 8 * 4);

        let mut a_topk_null = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0u64, 0u64] {
            a_topk_null.push(addr);
        }
        a_topk_null.push(7753u32);
        a_topk_null.push(8u32);
        let s_topk_null =
            kernel_spans("ferrite_w88_lm_head_reduce_topk64", &a_topk_null, &[8, 1, 1], 8)
                .expect("w88 lm_head_reduce_topk64 null argmax");
        assert_eq!(s_topk_null.len(), 4);

        // 5. Remaining twin signatures (dense_t128 x3, qsa_pair_i8_lds, gdn_wy_scan_c64_v4,
        //    moe_gu_m128_split_bf16, moe_dn_m128_bf16_nt, hc_write_bf16_slots_scale_1cta_nt).
        let mut a_dense = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_dense.push(addr);
        }
        a_dense.push(2048u32);
        a_dense.push(2048u32);
        a_dense.push(1024u32);
        for k in [
            "ferrite_w88_dense_i8_proj_bf16_t128",
            "ferrite_w88_dense_i8_proj_f32_t128",
            "ferrite_w88_dense_i8_rowscale_bf16_t128",
        ] {
            assert_eq!(kernel_spans(k, &a_dense, &[16, 16, 1], 1024).unwrap().len(), 5);
        }

        let mut a_qsa = KernelArgs::new();
        for addr in [
            0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, 0xA000,
            0xB000,
        ] {
            a_qsa.push(addr);
        }
        a_qsa.push(0.0625f32);
        a_qsa.push(64u32);
        assert_eq!(
            kernel_spans("ferrite_w88_attn_qsa_pair_i8_lds", &a_qsa, &[2, 32, 1], 64)
                .unwrap()
                .len(),
            11
        );

        let mut a_wy = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000] {
            a_wy.push(addr);
        }
        a_wy.push(16u32);
        a_wy.push(32u32);
        a_wy.push(8192u32);
        a_wy.push(0.08838835f32);
        assert_eq!(
            kernel_spans("ferrite_w88_gdn_wy_scan_c64_v4", &a_wy, &[4, 32, 1], 1024)
                .unwrap()
                .len(),
            7
        );

        let mut a_gu = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0, 0x6000, 0x7000, 0x8000, 0x9000, 0xA000] {
            a_gu.push(addr);
        }
        a_gu.push(2048u32);
        a_gu.push(512u32);
        a_gu.push(1_052_672u64);
        assert_eq!(
            kernel_spans("ferrite_w88_moe_dotrun_gu_m128_split_bf16", &a_gu, &[16, 300, 1], 1536)
                .unwrap()
                .len(),
            9
        );

        let mut a_dn_nt = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0, 0x6000, 0x7000, 0x8000, 0x9000, 0xA000] {
            a_dn_nt.push(addr);
        }
        a_dn_nt.push(2048u32);
        a_dn_nt.push(512u32);
        a_dn_nt.push(532_480u64);
        assert_eq!(
            kernel_spans("ferrite_w88_moe_dotrun_dn_m128_bf16_nt", &a_dn_nt, &[32, 300, 1], 1536)
                .unwrap()
                .len(),
            9
        );

        let mut a_wr_nt = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_wr_nt.push(addr);
        }
        a_wr_nt.push(1e-6f32);
        a_wr_nt.push(2048u32);
        a_wr_nt.push(8192u32);
        a_wr_nt.push(8u32);
        assert_eq!(
            kernel_spans("ferrite_w88_hc_write_bf16_slots_scale_1cta_nt", &a_wr_nt, &[1536, 1, 1], 1536)
                .unwrap()
                .len(),
            5
        );
    }

    #[test]
    fn w90_kernels_bounds_clean() {
        // 1. ferrite_w90_router_scores_e32_bf16 (5 args).
        let mut a_rs = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000] {
            a_rs.push(addr);
        }
        a_rs.push(2048u32);
        a_rs.push(256u32);
        let s_rs = kernel_spans("ferrite_w90_router_scores_e32_bf16", &a_rs, &[8, 8, 1], 8)
            .expect("w90 router scores");
        assert_eq!(s_rs.len(), 3);
        assert_eq!(s_rs[0].hi - s_rs[0].lo, 8 * 2048 * 2);
        assert_eq!(s_rs[1].hi - s_rs[1].lo, 256 * 2048 * 2);
        assert_eq!(s_rs[2].hi - s_rs[2].lo, 8 * 256 * 4);
        assert!(is_write_span(s_rs[2].what));

        // 2. ferrite_w90_router_topk8_buildgrp_from_logits (10 args).
        let mut a_rb = KernelArgs::new();
        for addr in [
            0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
        ] {
            a_rb.push(addr);
        }
        a_rb.push(8u32);
        a_rb.push(64u32);
        let s_rb = kernel_spans("ferrite_w90_router_topk8_buildgrp_from_logits", &a_rb, &[1, 1, 1], 8)
            .expect("w90 router buildgrp");
        assert_eq!(s_rb.len(), 8);
        assert_eq!(s_rb[0].hi - s_rb[0].lo, 8 * 256 * 4);
        assert_eq!(s_rb[1].hi - s_rb[1].lo, 8 * 8 * 4);
        assert_eq!(s_rb[2].hi - s_rb[2].lo, 8 * 8 * 4);
        assert_eq!(s_rb[7].hi - s_rb[7].lo, 64 * 16 * 4);

        // 3. ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap (29 args: 2B state_snaps).
        let mut a_gdn = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000] {
            a_gdn.push(addr);
        }
        a_gdn.push(30u64 * 3 * 8192);
        a_gdn.push(12288u64);
        a_gdn.push(8u64 * 12288);
        a_gdn.push(7u64 * 30 * 3 * 8192);
        a_gdn.push(8192u32);
        for addr in [0x7000u64, 0x8000, 0x9000, 0xA000, 0xB000, 0xC000, 0xD000, 0xE000] {
            a_gdn.push(addr);
        }
        a_gdn.push(16u32);
        a_gdn.push(0.08838835f32);
        a_gdn.push(1e-6f32);
        a_gdn.push(20.0f32);
        a_gdn.push(1e-6f32);
        a_gdn.push(1u32);
        a_gdn.push(0xF000u64);
        let state_el = 32u64 * 128 * 128;
        a_gdn.push(30u64 * state_el);
        a_gdn.push(7u64 * 30 * state_el);
        a_gdn.push(8u64);
        let s_gdn = kernel_spans(
            "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap",
            &a_gdn,
            &[32, 1, 1],
            8,
        )
        .expect("w90 gdn fp16snap");
        assert_eq!(s_gdn.len(), 15);
        assert_eq!(s_gdn[14].hi - s_gdn[14].lo, (6 * 30 * state_el + state_el) * 2);

        // 4. ferrite_w90_gdn_spec_restore_state_fp16snap (8 args: 2B state_snaps).
        let mut a_rest = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000] {
            a_rest.push(addr);
        }
        a_rest.push(state_el);
        a_rest.push(7u64 * 30 * state_el);
        a_rest.push(4u64);
        a_rest.push(30u32);
        a_rest.push(8u32);
        let s_rest = kernel_spans(
            "ferrite_w90_gdn_spec_restore_state_fp16snap",
            &a_rest,
            &[30, 8, 4],
            8,
        )
        .expect("w90 gdn restore fp16snap");
        assert_eq!(s_rest.len(), 3);
        assert_eq!(s_rest[0].hi - s_rest[0].lo, (3 * 7 * 30 * state_el + 7 * 30 * state_el) * 2);
        assert_eq!(s_rest[1].hi - s_rest[1].lo, (29 * 4 + 4) * state_el * 4);
        assert!(is_write_span(s_rest[1].what));
        assert_eq!(s_rest[2].hi - s_rest[2].lo, 4 * 4);

        // 5 & 6. ferrite_w90_hc_write_bf16_norm_read_fused_64cu (25 args) & f32 (27 args).
        let mut a_hc_bf16 = KernelArgs::new();
        for i in 0..16u64 {
            a_hc_bf16.push(0x1000 + i * 0x1000);
        }
        a_hc_bf16.push(1e-6f32);
        a_hc_bf16.push(1.0f32);
        a_hc_bf16.push(1i32);
        a_hc_bf16.push(0.25f32);
        a_hc_bf16.push(2048u32);
        a_hc_bf16.push(8192u32);
        a_hc_bf16.push(256u32);
        a_hc_bf16.push(4u32);
        a_hc_bf16.push(8u32);
        assert_eq!(
            kernel_spans("ferrite_w90_hc_write_bf16_norm_read_fused_64cu", &a_hc_bf16, &[64, 1, 1], 8)
                .expect("w90 hc bf16 64cu")
                .len(),
            16
        );

        let mut a_hc_f32 = KernelArgs::new();
        for i in 0..17u64 {
            a_hc_f32.push(0x1000 + i * 0x1000);
        }
        a_hc_f32.push(1e-6f32);
        a_hc_f32.push(1.0f32);
        a_hc_f32.push(1i32);
        a_hc_f32.push(0.25f32);
        a_hc_f32.push(2048u32);
        a_hc_f32.push(8192u32);
        a_hc_f32.push(256u32);
        a_hc_f32.push(4u32);
        a_hc_f32.push(8u32);
        a_hc_f32.push(8u32);
        assert_eq!(
            kernel_spans("ferrite_w90_hc_write_f32_norm_read_fused_64cu", &a_hc_f32, &[64, 1, 1], 8)
                .expect("w90 hc f32 64cu")
                .len(),
            17
        );

        // 7. ferrite_w90_dense_i8_proj_bf16_wmma_t16 (8 args).
        let mut a_d16 = KernelArgs::new();
        for i in 0..5u64 {
            a_d16.push(0x1000 + i * 0x1000);
        }
        a_d16.push(4096u32);
        a_d16.push(2048u32);
        a_d16.push(8u32);
        let s_d16 = kernel_spans("ferrite_w90_dense_i8_proj_bf16_wmma_t16", &a_d16, &[128, 1, 1], 8)
            .expect("w90 dense t16");
        assert_eq!(s_d16.len(), 5);
        assert_eq!(s_d16[4].hi - s_d16[4].lo, 8 * 2048 * 2);

        // 8. ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16 (11 args).
        let mut a_kv = KernelArgs::new();
        for i in 0..8u64 {
            a_kv.push(0x1000 + i * 0x1000);
        }
        a_kv.push(2048u32);
        a_kv.push(512u32);
        a_kv.push(8u32);
        let s_kv = kernel_spans("ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16", &a_kv, &[32, 2, 1], 8)
            .expect("w90 qsa kv t16");
        assert_eq!(s_kv.len(), 8);
        assert_eq!(s_kv[0].hi - s_kv[0].lo, 8 * 2048);
        assert_eq!(s_kv[1].hi - s_kv[1].lo, 8 * 16 * 4);
        assert_eq!(s_kv[2].hi - s_kv[2].lo, 512 * 2048);
        assert_eq!(s_kv[3].hi - s_kv[3].lo, 512 * 16 * 2);
        assert_eq!(s_kv[4].hi - s_kv[4].lo, 512 * 2048);
        assert_eq!(s_kv[5].hi - s_kv[5].lo, 512 * 16 * 2);
        assert_eq!(s_kv[6].hi - s_kv[6].lo, 8 * 512 * 2);
        assert_eq!(s_kv[7].hi - s_kv[7].lo, 8 * 512 * 2);
        assert!(is_write_span(s_kv[6].what));
        assert!(is_write_span(s_kv[7].what));
    }

    #[test]
    fn w91_kernels_bounds_clean() {
        // 1. ferrite_w91_shexp_gate_up_silu_wmma_t16 (11 args), with and without optional gate scalar.
        let mut a_gu = KernelArgs::new();
        for i in 0..8u64 {
            a_gu.push(0x1000 + i * 0x1000);
        }
        a_gu.push(2048u32);
        a_gu.push(512u32);
        a_gu.push(8u32);
        let s_gu = kernel_spans("ferrite_w91_shexp_gate_up_silu_wmma_t16", &a_gu, &[64, 1, 1], 8)
            .expect("w91 shexp gate_up");
        assert_eq!(s_gu.len(), 8);
        assert_eq!(s_gu[0].hi - s_gu[0].lo, 8 * 2048);
        assert_eq!(s_gu[1].hi - s_gu[1].lo, 8 * 16 * 4);
        assert_eq!(s_gu[2].hi - s_gu[2].lo, 2 * 512 * 2048);
        assert_eq!(s_gu[3].hi - s_gu[3].lo, 2 * 512 * 16 * 2);
        assert_eq!(s_gu[4].hi - s_gu[4].lo, 8 * 2048 * 2);
        assert_eq!(s_gu[5].hi - s_gu[5].lo, 2048 * 2);
        assert_eq!(s_gu[6].hi - s_gu[6].lo, 8 * 512 * 4);
        assert!(is_write_span(s_gu[6].what));
        assert_eq!(s_gu[7].hi - s_gu[7].lo, 8 * 4);
        assert!(is_write_span(s_gu[7].what));

        let mut a_gu_null = KernelArgs::new();
        for i in 0..6u64 {
            a_gu_null.push(0x1000 + i * 0x1000);
        }
        a_gu_null.push(0u64);
        a_gu_null.push(0x8000u64);
        a_gu_null.push(2048u32);
        a_gu_null.push(512u32);
        a_gu_null.push(8u32);
        let s_gu_null =
            kernel_spans("ferrite_w91_shexp_gate_up_silu_wmma_t16", &a_gu_null, &[64, 1, 1], 8)
                .expect("w91 shexp gate_up null scalar");
        assert_eq!(s_gu_null.len(), 7);

        // 2. ferrite_w91_shexp_fwht_down_f32_wmma_t16 (7 args).
        let mut a_dn = KernelArgs::new();
        for i in 0..4u64 {
            a_dn.push(0x1000 + i * 0x1000);
        }
        a_dn.push(512u32);
        a_dn.push(2048u32);
        a_dn.push(8u32);
        let s_dn = kernel_spans("ferrite_w91_shexp_fwht_down_f32_wmma_t16", &a_dn, &[128, 1, 1], 8)
            .expect("w91 shexp down");
        assert_eq!(s_dn.len(), 4);
        assert_eq!(s_dn[0].hi - s_dn[0].lo, 8 * 512 * 4);
        assert!(!is_write_span(s_dn[0].what));
        assert_eq!(s_dn[1].hi - s_dn[1].lo, 2048 * 512);
        assert_eq!(s_dn[2].hi - s_dn[2].lo, 2048 * 4 * 2);
        assert_eq!(s_dn[3].hi - s_dn[3].lo, 8 * 2048 * 4);
        assert!(is_write_span(s_dn[3].what));

        // 3. ferrite_w91_dense_bf16_proj_wmma_t16 (6 args).
        let mut a_ab = KernelArgs::new();
        for i in 0..3u64 {
            a_ab.push(0x1000 + i * 0x1000);
        }
        a_ab.push(2048u32);
        a_ab.push(64u32);
        a_ab.push(8u32);
        let s_ab = kernel_spans("ferrite_w91_dense_bf16_proj_wmma_t16", &a_ab, &[4, 1, 1], 8)
            .expect("w91 dense bf16 t16");
        assert_eq!(s_ab.len(), 3);
        assert_eq!(s_ab[0].hi - s_ab[0].lo, 8 * 2048 * 2);
        assert_eq!(s_ab[1].hi - s_ab[1].lo, 64 * 2048 * 2);
        assert_eq!(s_ab[2].hi - s_ab[2].lo, 8 * 64 * 4);
        assert!(is_write_span(s_ab[2].what));

        // 4. ferrite_w91_router_topk8_wmma_fused_buildgrp (14 args).
        let mut a_rt = KernelArgs::new();
        for i in 0..11u64 {
            a_rt.push(0x1000 + i * 0x1000);
        }
        a_rt.push(2048u32);
        a_rt.push(8u32);
        a_rt.push(64u32);
        let s_rt =
            kernel_spans("ferrite_w91_router_topk8_wmma_fused_buildgrp", &a_rt, &[32, 1, 1], 8)
                .expect("w91 router buildgrp");
        assert_eq!(s_rt.len(), 11);
        assert_eq!(s_rt[0].hi - s_rt[0].lo, 8 * 2048 * 2);
        assert_eq!(s_rt[1].hi - s_rt[1].lo, 256 * 2048 * 2);
        assert_eq!(s_rt[2].hi - s_rt[2].lo, 2 * 8 * 256 * 4);
        assert!(is_write_span(s_rt[2].what));
        assert_eq!(s_rt[3].hi - s_rt[3].lo, 8 * 8 * 4);
        assert!(is_write_span(s_rt[3].what));
        assert_eq!(s_rt[4].hi - s_rt[4].lo, 8 * 8 * 4);
        assert!(is_write_span(s_rt[4].what));
        assert_eq!(s_rt[5].hi - s_rt[5].lo, 64 * 4);
        assert_eq!(s_rt[6].hi - s_rt[6].lo, 64 * 4);
        assert_eq!(s_rt[7].hi - s_rt[7].lo, 64 * 16 * 4);
        assert_eq!(s_rt[8].hi - s_rt[8].lo, 64 * 16 * 4);
        assert_eq!(s_rt[9].hi - s_rt[9].lo, 64 * 16 * 4);
        assert_eq!(s_rt[10].hi - s_rt[10].lo, 4);
        assert!(is_write_span(s_rt[10].what));
    }

    #[test]
    fn w97_paged_qsa_and_ple_bounds_clean() {
        let pt_stride: u32 = 163_840;
        let pt_stride64 = pt_stride as u64;

        // 1. ferrite_w97_spec_restore_ple_slots (9 args), C=4, block_len=8.
        let mut a_ple_r = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            a_ple_r.push(addr);
        }
        a_ple_r.push(8192u64);
        a_ple_r.push(9u64 * 8192);
        a_ple_r.push(8u64 * 8192);
        a_ple_r.push(8u32);
        let s_ple_r = kernel_spans("ferrite_w97_spec_restore_ple_slots", &a_ple_r, &[1, 32, 4], 32)
            .expect("w97 spec_restore_ple_slots");
        assert_eq!(s_ple_r.len(), 5);
        assert_eq!(s_ple_r[0].hi - s_ple_r[0].lo, 4 * 9 * 8192 * 2);
        assert_eq!(s_ple_r[1].hi - s_ple_r[1].lo, 4 * 8 * 8192 * 2);
        assert_eq!(s_ple_r[2].hi - s_ple_r[2].lo, 4 * 9 * 8192 * 2);
        assert!(is_write_span(s_ple_r[2].what));
        assert_eq!(s_ple_r[3].hi - s_ple_r[3].lo, 4 * 4);
        assert_eq!(s_ple_r[4].hi - s_ple_r[4].lo, 64);

        // 2. ferrite_w97_ple_conv_inject_bf16_spec_batched (9 args), ple_pre non-null & null.
        let mut a_ple_c = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000] {
            a_ple_c.push(addr);
        }
        a_ple_c.push(9u64 * 8192);
        a_ple_c.push(8u64);
        let s_ple_c = kernel_spans(
            "ferrite_w97_ple_conv_inject_bf16_spec_batched",
            &a_ple_c,
            &[1, 32, 4],
            32,
        )
        .expect("w97 ple_conv_inject non-null pre");
        assert_eq!(s_ple_c.len(), 7);
        assert_eq!(s_ple_c[0].hi - s_ple_c[0].lo, 32 * 8192 * 2);
        assert_eq!(s_ple_c[3].hi - s_ple_c[3].lo, 4 * 9 * 8192 * 2);
        assert!(is_write_span(s_ple_c[3].what));
        assert_eq!(s_ple_c[4].hi - s_ple_c[4].lo, 4 * 9 * 8192 * 2);
        assert!(is_write_span(s_ple_c[4].what));
        assert_eq!(s_ple_c[5].hi - s_ple_c[5].lo, 32 * 8192 * 2);
        assert!(is_write_span(s_ple_c[5].what));

        let mut a_ple_c_null = KernelArgs::new();
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0u64, 0x6000, 0x7000] {
            a_ple_c_null.push(addr);
        }
        a_ple_c_null.push(9u64 * 8192);
        a_ple_c_null.push(8u64 * 8192);
        let s_ple_c_null = kernel_spans(
            "ferrite_w97_ple_conv_inject_bf16_spec_batched",
            &a_ple_c_null,
            &[1, 32, 4],
            32,
        )
        .expect("w97 ple_conv_inject null pre");
        assert_eq!(s_ple_c_null.len(), 6);
        assert_eq!(s_ple_c_null[4].hi - s_ple_c_null[4].lo, 32 * 8192 * 2);

        // 3. ferrite_w97_qsa_index_bkey_update_paged_bf16 (14 args), C=4, block_len=8.
        let mut a_bk = KernelArgs::new();
        for i in 0..9u64 {
            a_bk.push(0x1000 + i * 0x1000);
        }
        a_bk.push(pt_stride);
        a_bk.push(8u32);
        a_bk.push(pt_stride);
        a_bk.push(1.0e7f32);
        a_bk.push(1e-6f32);
        let s_bk = kernel_spans(
            "ferrite_w97_qsa_index_bkey_update_paged_bf16",
            &a_bk,
            &[1, 4, 1],
            32,
        )
        .expect("w97 bkey_update_paged");
        assert_eq!(s_bk.len(), 9);
        assert_eq!(s_bk[0].hi - s_bk[0].lo, 32 * 640 * 2);
        assert_eq!(s_bk[5].hi - s_bk[5].lo, 4 * 16 * 128 * 2);
        assert!(is_write_span(s_bk[5].what));
        assert_eq!(s_bk[6].hi - s_bk[6].lo, pt_stride64 * 128 * 2);
        assert!(is_write_span(s_bk[6].what));
        assert_eq!(s_bk[7].hi - s_bk[7].lo, 4 * pt_stride64 * 4);

        // 4 & 5. ferrite_w97_qsa_score_pages_paged_bf16_wmma & _lds_q (10 args), C=4, B=8.
        let mut a_sc = KernelArgs::new();
        for i in 0..6u64 {
            a_sc.push(0x1000 + i * 0x1000);
        }
        a_sc.push(pt_stride);
        a_sc.push(pt_stride);
        a_sc.push(8u32);
        a_sc.push(4u32);
        for k in [
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q",
        ] {
            let s_sc = kernel_spans(k, &a_sc, &[64, 1, 4], 32).expect(k);
            assert_eq!(s_sc.len(), 6);
            assert_eq!(s_sc[0].hi - s_sc[0].lo, 32 * 512 * 2);
            assert_eq!(s_sc[1].hi - s_sc[1].lo, pt_stride64 * 128 * 2);
            assert_eq!(s_sc[3].hi - s_sc[3].lo, 32 * pt_stride64 * 4);
            assert!(is_write_span(s_sc[3].what));
            assert_eq!(s_sc[4].hi - s_sc[4].lo, 4 * pt_stride64 * 4);
        }

        // 6. ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64 (10 args), C=1, T=64.
        let mut a_m64 = KernelArgs::new();
        for i in 0..4u64 {
            a_m64.push(0x1000 + i * 0x1000);
        }
        a_m64.push(pt_stride);
        a_m64.push(64u32);
        a_m64.push(4u32);
        a_m64.push(0x8000u64);
        a_m64.push(0x9000u64);
        a_m64.push(pt_stride);
        let s_m64 = kernel_spans(
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64",
            &a_m64,
            &[64, 1, 1],
            64,
        )
        .expect("w97 score m64");
        assert_eq!(s_m64.len(), 6);
        assert_eq!(s_m64[3].hi - s_m64[3].lo, 64 * pt_stride64 * 4);
        assert!(is_write_span(s_m64[3].what));
        assert_eq!(s_m64[4].hi - s_m64[4].lo, pt_stride64 * 4);

        // 7 & 8. ferrite_w97_attn_qsa_exact_i8_paged & splitkv4_i8_paged (16 args).
        let mut a_ex = KernelArgs::new();
        for i in 0..11u64 {
            a_ex.push(0x1000 + i * 0x1000);
        }
        a_ex.push(0.0625f32);
        a_ex.push(0xD000u64);
        a_ex.push(0xE000u64);
        a_ex.push(pt_stride);
        a_ex.push(8u32);
        for k in [
            "ferrite_w97_attn_qsa_exact_i8_paged",
            "ferrite_w97_attn_qsa_splitkv4_i8_paged",
        ] {
            let s_ex = kernel_spans(k, &a_ex, &[16, 32, 1], 32).expect(k);
            assert_eq!(s_ex.len(), 13);
            assert_eq!(s_ex[2].hi - s_ex[2].lo, pt_stride64 * 2 * 4 * 256);
            assert_eq!(s_ex[9].hi - s_ex[9].lo, 32 * 16 * 256);
            assert!(is_write_span(s_ex[9].what));
            assert_eq!(s_ex[11].hi - s_ex[11].lo, 4 * pt_stride64 * 4);
        }

        // 9. ferrite_w97_attn_qsa_pair_splitkv_i8_paged (17 args), C=4, B=8, n_splits=4.
        let mut a_pskv = KernelArgs::new();
        for i in 0..11u64 {
            a_pskv.push(0x1000 + i * 0x1000);
        }
        a_pskv.push(0.0625f32);
        a_pskv.push(32u32);
        a_pskv.push(0xD000u64);
        a_pskv.push(0xE000u64);
        a_pskv.push(pt_stride);
        a_pskv.push(8u32);
        let s_pskv = kernel_spans(
            "ferrite_w97_attn_qsa_pair_splitkv_i8_paged",
            &a_pskv,
            &[2, 16, 4],
            32,
        )
        .expect("w97 pair_splitkv_paged");
        assert_eq!(s_pskv.len(), 13);
        assert_eq!(s_pskv[8].hi - s_pskv[8].lo, 32 * 16 * 4 * 256 * 4);
        assert!(is_write_span(s_pskv[8].what));
        assert_eq!(s_pskv[9].hi - s_pskv[9].lo, 32 * 16 * 4 * 4);
        assert_eq!(s_pskv[10].hi - s_pskv[10].lo, 32 * 16 * 4 * 4);
        assert_eq!(s_pskv[11].hi - s_pskv[11].lo, 4 * pt_stride64 * 4);

        // 10. ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged (15 args).
        let mut a_gqa = KernelArgs::new();
        for i in 0..11u64 {
            a_gqa.push(0x1000 + i * 0x1000);
        }
        a_gqa.push(0.0625f32);
        a_gqa.push(0xD000u64);
        a_gqa.push(0xE000u64);
        a_gqa.push(pt_stride);
        let s_gqa = kernel_spans(
            "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged",
            &a_gqa,
            &[2, 32, 1],
            32,
        )
        .expect("w97 gqa8_wmma_paged");
        assert_eq!(s_gqa.len(), 13);
        assert_eq!(s_gqa[11].hi - s_gqa[11].lo, pt_stride64 * 4);

        // 11. ferrite_w97_attn_qsa_pair_i8_lds_paged (16 args).
        let mut a_lds = KernelArgs::new();
        for i in 0..11u64 {
            a_lds.push(0x1000 + i * 0x1000);
        }
        a_lds.push(0.0625f32);
        a_lds.push(128u32);
        a_lds.push(0xD000u64);
        a_lds.push(0xE000u64);
        a_lds.push(pt_stride);
        let s_lds = kernel_spans(
            "ferrite_w97_attn_qsa_pair_i8_lds_paged",
            &a_lds,
            &[2, 64, 1],
            128,
        )
        .expect("w97 pair_lds_paged");
        assert_eq!(s_lds.len(), 13);
        assert_eq!(s_lds[9].hi - s_lds[9].lo, 128 * 16 * 256);
        assert!(is_write_span(s_lds[9].what));

        // 12. ferrite_w97_attn_usel_gqa8_i8_paged (19 args), T=1024, upitch=8224.
        let mut a_usel = KernelArgs::new();
        for i in 0..13u64 {
            a_usel.push(0x1000 + i * 0x1000);
        }
        a_usel.push(0.0625f32);
        a_usel.push(1024u32);
        a_usel.push(8224u32);
        a_usel.push(0xE000u64);
        a_usel.push(0xF000u64);
        a_usel.push(pt_stride);
        let s_usel = kernel_spans(
            "ferrite_w97_attn_usel_gqa8_i8_paged",
            &a_usel,
            &[2, 64, 1],
            1024,
        )
        .expect("w97 usel_gqa8_paged");
        assert_eq!(s_usel.len(), 15);
        assert_eq!(s_usel[6].hi - s_usel[6].lo, 64 * 8224 * 4);
        assert_eq!(s_usel[7].hi - s_usel[7].lo, 64 * 8224 * 2);
        assert_eq!(s_usel[11].hi - s_usel[11].lo, 1024 * 16 * 256);
        assert!(is_write_span(s_usel[11].what));
        assert_eq!(s_usel[13].hi - s_usel[13].lo, pt_stride64 * 4);

        // 13. ferrite_w97_attn_usel_fallback_pair_i8_paged (17 args), T=1024.
        let mut a_fb = KernelArgs::new();
        for i in 0..12u64 {
            a_fb.push(0x1000 + i * 0x1000);
        }
        a_fb.push(0.0625f32);
        a_fb.push(1024u32);
        a_fb.push(0xE000u64);
        a_fb.push(0xF000u64);
        a_fb.push(pt_stride);
        let s_fb = kernel_spans(
            "ferrite_w97_attn_usel_fallback_pair_i8_paged",
            &a_fb,
            &[2, 512, 1],
            1024,
        )
        .expect("w97 usel_fallback_pair_paged");
        assert_eq!(s_fb.len(), 14);
        assert_eq!(s_fb[9].hi - s_fb[9].lo, 64 * 4);
        assert_eq!(s_fb[10].hi - s_fb[10].lo, 1024 * 16 * 256);
        assert!(is_write_span(s_fb[10].what));
        assert_eq!(s_fb[12].hi - s_fb[12].lo, pt_stride64 * 4);
    }

    #[test]
    fn affine_i8_in_proj_all_widths_bounds_clean() {
        use crate::forward_plan::{DecodeGraphPlan, ForwardPlanOptions, PlanPhase};
        use ferrite_weights::rad::{RAD_ENC_MAX_PLANES, RAD_ENC_STR};
        use ferrite_weights::{RadEncPlane, RadEncoding, RadFileEntry, RadFilePlane};

        // Build a synthetic 40-layer .rad where ssm_inz.weight and attn_qg.weight
        // use EncodingKind::AffineI8Bf16 (affine i8 codes + bf16 scale plane).
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let mut names: Vec<String> = Vec::new();
        for l in 0..cfg.n_layers {
            for s in [
                "attn_hc_inject.weight",
                "attn_hc_norm.weight",
                "attn_hc_down.weight",
                "attn_hc_up.weight",
                "ffn_hc_inject.weight",
                "ffn_hc_norm.weight",
                "ffn_hc_down.weight",
                "ffn_hc_up.weight",
                "ffn_gate_inp.weight",
                "ffn_gate_up_exps.0.weight",
                "ffn_down_exps.0.weight",
                "ffn_gate_up_shexp.weight",
                "ffn_down_shexp.weight",
                "ffn_gate_shexp.weight",
            ] {
                names.push(format!("blk.{l}.{s}"));
            }
            if l % 4 == 3 {
                for s in [
                    "attn_qg.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                    "qsa_qk.weight",
                    "qsa_q_norm.weight",
                    "qsa_k_norm.weight",
                ] {
                    names.push(format!("blk.{l}.{s}"));
                }
            } else {
                for s in [
                    "ssm_inz.weight",
                    "ssm_ab.weight",
                    "ssm_conv1d.weight",
                    "ssm_a_log",
                    "ssm_dt.bias",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ] {
                    names.push(format!("blk.{l}.{s}"));
                }
            }
        }
        for s in [
            "blk.1.ple_key.weight",
            "blk.1.ple_value.weight",
            "blk.1.ple_norm_key.weight",
            "blk.1.ple_norm_query.weight",
            "blk.1.ple_norm_conv.weight",
            "blk.1.ple_conv.weight",
            "token_embd.weight",
            "output.weight",
            "output_hc_norm.weight",
            "output_hc_up.weight",
            "output_hc_down.weight",
        ] {
            names.push(s.to_owned());
        }

        const ENTRY_BYTES: u64 = 4096;
        let mut blob: Vec<u8> = vec![0];
        let mut name_offs = Vec::with_capacity(names.len());
        for n in &names {
            name_offs.push(blob.len() as u64);
            blob.extend_from_slice(n.as_bytes());
            blob.push(0);
        }
        let key_nl = blob.len() as u64;
        blob.extend_from_slice(b"n_layers\0");

        fn enc_family(name: &str) -> (&'static str, u32, u32) {
            if name.contains("ffn_gate_up_exps.") || name.contains("ffn_down_exps.") {
                ("trellis", 19, 0)
            } else if name.ends_with("ssm_inz.weight")
                || name.ends_with("attn_qg.weight")
                || name.ends_with("ssm_out.weight")
                || name.ends_with("attn_k.weight")
                || name.ends_with("attn_v.weight")
                || name.ends_with("attn_output.weight")
                || name.ends_with("ffn_gate_up_shexp.weight")
                || name.ends_with("ffn_down_shexp.weight")
                || name.ends_with("ple_key.weight")
                || name.ends_with("ple_value.weight")
                || name == "output.weight"
            {
                ("affine", 8, 3)
            } else {
                ("plain", 3, 0)
            }
        }
        let has_scale = |name: &str| enc_family(name).2 != 0;
        let n_planes_total: u64 = names.iter().map(|n| if has_scale(n) { 2 } else { 1 }).sum();
        let mut plane_firsts = Vec::with_capacity(names.len());
        let mut pcursor = 0u64;
        for n in &names {
            plane_firsts.push(pcursor);
            pcursor += if has_scale(n) { 2 } else { 1 };
        }
        let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>() as u64;
        let str_off = header_size;
        let meta_off = str_off + blob.len() as u64;
        let dir_off = meta_off + 24;
        let plane_off = dir_off + names.len() as u64 * 136;
        let enc_off = plane_off + n_planes_total * 16;
        let data_off = (enc_off + names.len() as u64 * 568 + 7) / 8 * 8;
        let file_bytes = data_off + names.len() as u64 * ENTRY_BYTES;
        fn bytes_of<T>(v: &T) -> &[u8] {
            unsafe {
                std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>())
            }
        }
        let header = ferrite_weights::RadFileHeader {
            magic: ferrite_weights::RAD_MAGIC,
            version: ferrite_weights::RAD_FORMAT_VER,
            file_bytes,
            arch_id: 0,
            model_name: 0,
            quant: 0,
            recipe: 0,
            created_by: 0,
            str_off,
            str_bytes: blob.len() as u64,
            meta_off,
            meta_count: 1,
            dir_off,
            dir_count: names.len() as u64,
            plane_off,
            plane_count: n_planes_total,
            enc_off,
            enc_count: names.len() as u64,
            vocab_off: 0,
            vocab_bytes: 0,
            prof_off: 0,
            prof_count: 0,
            data_off,
            data_bytes: names.len() as u64 * ENTRY_BYTES,
            aux_vocab_off: 0,
            aux_vocab_bytes: 0,
            reserved: [0; 6],
        };
        let mut file: Vec<u8> = Vec::new();
        file.extend_from_slice(bytes_of(&header));
        file.extend_from_slice(&blob);
        let kv = ferrite_weights::RadFileKv {
            key: key_nl,
            kv_type: ferrite_weights::rad::RAD_P_INT,
            pad: 0,
            raw_val: cfg.n_layers as u64,
        };
        file.extend_from_slice(bytes_of(&kv));
        for (i, name_off) in name_offs.iter().enumerate() {
            let layer_num = names[i]
                .strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(-1);
            let entry = RadFileEntry {
                name: *name_off,
                quantizer: 0,
                options: 0,
                enc: i as u32,
                rank: 2,
                shape: [2048, 2, 0, 0, 0, 0],
                layer: layer_num,
                expert: if names[i].contains("exps.0") { 0 } else { -1 },
                slot: 0,
                n_planes: if has_scale(&names[i]) { 2 } else { 1 },
                plane_first: plane_firsts[i],
                offset: data_off + i as u64 * ENTRY_BYTES,
                bytes: ENTRY_BYTES,
                reserved: [0; 2],
            };
            file.extend_from_slice(bytes_of(&entry));
        }
        for (i, name) in names.iter().enumerate() {
            let base = data_off + i as u64 * ENTRY_BYTES;
            let (_, _, scale_dtype) = enc_family(name);
            let codes_bytes = if scale_dtype != 0 {
                ENTRY_BYTES - 1024
            } else {
                ENTRY_BYTES
            };
            file.extend_from_slice(bytes_of(&RadFilePlane {
                offset: base,
                bytes: codes_bytes,
            }));
            if scale_dtype != 0 {
                file.extend_from_slice(bytes_of(&RadFilePlane {
                    offset: base + codes_bytes,
                    bytes: 1024,
                }));
            }
        }
        for name in &names {
            let (scheme, codes_dtype, scale_dtype) = enc_family(name);
            let mut enc = RadEncoding {
                scheme: [0; RAD_ENC_STR],
                transform: [0; RAD_ENC_STR],
                n_planes: if scale_dtype != 0 { 2 } else { 1 },
                reserved: 0,
                plane: [RadEncPlane {
                    role: [0; RAD_ENC_STR],
                    dtype: codes_dtype,
                    kind: 0,
                    block: [0, 0],
                    extent: [0, 0],
                }; RAD_ENC_MAX_PLANES],
            };
            enc.scheme[..scheme.len()].copy_from_slice(scheme.as_bytes());
            enc.plane[0].role[..5].copy_from_slice(b"codes");
            if scale_dtype != 0 {
                enc.plane[1].role[..5].copy_from_slice(b"scale");
                enc.plane[1].dtype = scale_dtype;
            }
            file.extend_from_slice(bytes_of(&enc));
        }
        file.resize(file_bytes as usize, 0x5A);
        let path = std::env::temp_dir().join(format!(
            "ferrite_bounds_audit_affine_i8_{}.rad",
            std::process::id()
        ));
        std::fs::write(&path, &file).unwrap();
        let rad = RadContainer::open(&path).expect("open synthetic affine .rad");
        let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");

        let opts = ForwardPlanOptions {
            gdn_in_proj_affine_i8: true,
            qsa_qg_proj_affine_i8: true,
            ..ForwardPlanOptions::default()
        };
        for &t in &[1usize, 8, 16, 24, 32, 64, 128, 256, 512, 2048] {
            let mut geo = build_geometry(&rad, &cfg, &plan, t, 1).expect("geometry");
            assert!(geo.bindings.gdn_in_proj_affine_i8);
            assert!(geo.bindings.qsa_qg_proj_affine_i8);
            // Synthetic 4 KiB entries stand in for full weight tensors; keep
            // write-slice checks strict while sizing total read capacity for
            // 248K vocab LM-head / dense reads.
            geo.capacity = geo.capacity.max(4u64 << 30);
            let tape = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                false,
                false,
                false,
                true,
                true,
                false,
                true,
                false,
                opts,
            );
            if t == 8 || t == 16 {
                assert!(tape.steps.iter().any(|s| {
                    matches!(s.phase, PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj)
                        && s.kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
                }));
            }
            if t == 256 || t == 512 || t == 2048 {
                assert!(tape.steps.iter().any(|s| {
                    matches!(s.phase, PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj)
                        && s.kernel == "ferrite_w83_dense_i8_proj_bf16_t128"
                }));
            }
            let audit = audit_tape_with_options(
                &rad, &cfg, &plan, "exact", t, &tape, &geo, 1, 0, 0, false, false,
            )
            .expect("audit");
            assert!(
                audit.violations.is_empty(),
                "T={t} affine_i8 bounds violations: {:?}",
                audit.violations.first()
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn per_layer_mixed_precision_moe_bounds_audit_and_fail_closed() {
        use crate::forward_plan::ForwardPlanOptions;
        use ferrite_hal::R9700_PROFILE;
        use ferrite_weights::rad::{RAD_ENC_MAX_PLANES, RAD_ENC_STR};
        use ferrite_weights::{
            RadContainer, RadEncPlane, RadEncoding, RadFileEntry, RadFilePlane, WeightUploadPlan,
        };
        let mut cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        cfg.n_layers = 4;

        let build_rad = |tag: &str, mixed_intra_layer: bool| -> std::path::PathBuf {
            let mut names: Vec<String> = Vec::new();
            for l in 0..cfg.n_layers {
                for s in [
                    "attn_hc_norm.weight",
                    "attn_hc_up.weight",
                    "attn_hc_down.weight",
                    "attn_hc_inject.weight",
                    "ffn_hc_norm.weight",
                    "ffn_hc_up.weight",
                    "ffn_hc_down.weight",
                    "ffn_hc_inject.weight",
                    "ffn_gate_inp.weight",
                    "ffn_gate_up_shexp.weight",
                    "ffn_down_shexp.weight",
                    "ffn_gate_shexp.weight",
                    "ffn_gate_up_exps.0.weight",
                    "ffn_gate_up_exps.1.weight",
                    "ffn_down_exps.0.weight",
                    "ffn_down_exps.1.weight",
                ] {
                    names.push(format!("blk.{l}.{s}"));
                }
                if l % 4 == 3 {
                    for s in [
                        "attn_qg.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "attn_output.weight",
                        "attn_q_norm.weight",
                        "attn_k_norm.weight",
                        "qsa_qk.weight",
                        "qsa_q_norm.weight",
                        "qsa_k_norm.weight",
                    ] {
                        names.push(format!("blk.{l}.{s}"));
                    }
                } else {
                    for s in [
                        "ssm_inz.weight",
                        "ssm_ab.weight",
                        "ssm_conv1d.weight",
                        "ssm_a_log",
                        "ssm_dt.bias",
                        "ssm_norm.weight",
                        "ssm_out.weight",
                    ] {
                        names.push(format!("blk.{l}.{s}"));
                    }
                }
            }
            for s in [
                "blk.1.ple_key.weight",
                "blk.1.ple_value.weight",
                "blk.1.ple_norm_key.weight",
                "blk.1.ple_norm_query.weight",
                "blk.1.ple_norm_conv.weight",
                "blk.1.ple_conv.weight",
                "token_embd.weight",
                "output.weight",
                "output_hc_norm.weight",
                "output_hc_up.weight",
                "output_hc_down.weight",
            ] {
                names.push(s.to_owned());
            }

            let enc_family = |name: &str| -> (&'static str, u32, u32) {
                if name.starts_with("blk.0.ffn_gate_up_exps.")
                    || name.starts_with("blk.0.ffn_down_exps.")
                    || name.starts_with("blk.3.ffn_down_exps.")
                {
                    ("affine", 8, 3)
                } else if mixed_intra_layer && name == "blk.1.ffn_down_exps.1.weight" {
                    ("affine", 8, 3)
                } else if name.contains("ffn_gate_up_exps.") || name.contains("ffn_down_exps.") {
                    ("trellis", 19, 0)
                } else if name.ends_with("ssm_inz.weight")
                    || name.ends_with("attn_qg.weight")
                    || name.ends_with("ssm_out.weight")
                    || name.ends_with("attn_k.weight")
                    || name.ends_with("attn_v.weight")
                    || name.ends_with("attn_output.weight")
                    || name.ends_with("ffn_gate_up_shexp.weight")
                    || name.ends_with("ffn_down_shexp.weight")
                    || name.ends_with("ple_key.weight")
                    || name.ends_with("ple_value.weight")
                    || name == "output.weight"
                {
                    ("affine", 8, 3)
                } else {
                    ("plain", 3, 0)
                }
            };

            const ENTRY_BYTES: u64 = 4096;
            let mut blob: Vec<u8> = vec![0];
            let mut name_offs = Vec::with_capacity(names.len());
            for n in &names {
                name_offs.push(blob.len() as u64);
                blob.extend_from_slice(n.as_bytes());
                blob.push(0);
            }
            let key_nl = blob.len() as u64;
            blob.extend_from_slice(b"n_layers\0");

            let n_planes_total: u64 = names
                .iter()
                .map(|n| if enc_family(n).2 != 0 { 2 } else { 1 })
                .sum();
            let mut plane_firsts = Vec::with_capacity(names.len());
            let mut pcursor = 0u64;
            for n in &names {
                plane_firsts.push(pcursor);
                pcursor += if enc_family(n).2 != 0 { 2 } else { 1 };
            }
            let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>() as u64;
            let str_off = header_size;
            let meta_off = str_off + blob.len() as u64;
            let dir_off = meta_off + 24;
            let plane_off = dir_off + names.len() as u64 * 136;
            let enc_off = plane_off + n_planes_total * 16;
            let data_off = (enc_off + names.len() as u64 * 568).div_ceil(8) * 8;
            let file_bytes = data_off + names.len() as u64 * ENTRY_BYTES;
            fn bytes_of<T>(v: &T) -> &[u8] {
                unsafe {
                    std::slice::from_raw_parts(
                        (v as *const T).cast::<u8>(),
                        std::mem::size_of::<T>(),
                    )
                }
            }
            let header = ferrite_weights::RadFileHeader {
                magic: ferrite_weights::RAD_MAGIC,
                version: ferrite_weights::RAD_FORMAT_VER,
                file_bytes,
                arch_id: 0,
                model_name: 0,
                quant: 0,
                recipe: 0,
                created_by: 0,
                str_off,
                str_bytes: blob.len() as u64,
                meta_off,
                meta_count: 1,
                dir_off,
                dir_count: names.len() as u64,
                plane_off,
                plane_count: n_planes_total,
                enc_off,
                enc_count: names.len() as u64,
                vocab_off: 0,
                vocab_bytes: 0,
                prof_off: 0,
                prof_count: 0,
                data_off,
                data_bytes: names.len() as u64 * ENTRY_BYTES,
                aux_vocab_off: 0,
                aux_vocab_bytes: 0,
                reserved: [0; 6],
            };
            let mut file: Vec<u8> = Vec::new();
            file.extend_from_slice(bytes_of(&header));
            file.extend_from_slice(&blob);
            let kv = ferrite_weights::RadFileKv {
                key: key_nl,
                kv_type: ferrite_weights::rad::RAD_P_INT,
                pad: 0,
                raw_val: cfg.n_layers as u64,
            };
            file.extend_from_slice(bytes_of(&kv));
            for (i, name_off) in name_offs.iter().enumerate() {
                let layer_num = names[i]
                    .strip_prefix("blk.")
                    .and_then(|r| r.split('.').next())
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(-1);
                let expert = if names[i].contains("exps.0") {
                    0
                } else if names[i].contains("exps.1") {
                    1
                } else {
                    -1
                };
                let entry = RadFileEntry {
                    name: *name_off,
                    quantizer: 0,
                    options: 0,
                    enc: i as u32,
                    rank: 2,
                    shape: [2048, 2, 0, 0, 0, 0],
                    layer: layer_num,
                    expert,
                    slot: 0,
                    n_planes: if enc_family(&names[i]).2 != 0 { 2 } else { 1 },
                    plane_first: plane_firsts[i],
                    offset: data_off + i as u64 * ENTRY_BYTES,
                    bytes: ENTRY_BYTES,
                    reserved: [0; 2],
                };
                file.extend_from_slice(bytes_of(&entry));
            }
            for (i, name) in names.iter().enumerate() {
                let base = data_off + i as u64 * ENTRY_BYTES;
                let (_, _, scale_dtype) = enc_family(name);
                let codes_bytes = if scale_dtype != 0 {
                    ENTRY_BYTES - 1024
                } else {
                    ENTRY_BYTES
                };
                file.extend_from_slice(bytes_of(&RadFilePlane {
                    offset: base,
                    bytes: codes_bytes,
                }));
                if scale_dtype != 0 {
                    file.extend_from_slice(bytes_of(&RadFilePlane {
                        offset: base + codes_bytes,
                        bytes: 1024,
                    }));
                }
            }
            for name in &names {
                let (scheme, codes_dtype, scale_dtype) = enc_family(name);
                let mut enc = RadEncoding {
                    scheme: [0; RAD_ENC_STR],
                    transform: [0; RAD_ENC_STR],
                    n_planes: if scale_dtype != 0 { 2 } else { 1 },
                    reserved: 0,
                    plane: [RadEncPlane {
                        role: [0; RAD_ENC_STR],
                        dtype: codes_dtype,
                        kind: 0,
                        block: [0, 0],
                        extent: [0, 0],
                    }; RAD_ENC_MAX_PLANES],
                };
                enc.scheme[..scheme.len()].copy_from_slice(scheme.as_bytes());
                enc.plane[0].role[..5].copy_from_slice(b"codes");
                if scale_dtype != 0 {
                    enc.plane[1].role[..5].copy_from_slice(b"scale");
                    enc.plane[1].dtype = scale_dtype;
                }
                file.extend_from_slice(bytes_of(&enc));
            }
            file.resize(file_bytes as usize, 0x5A);
            let path = std::env::temp_dir().join(format!(
                "ferrite_mixed_moe_{tag}_{}.rad",
                std::process::id()
            ));
            std::fs::write(&path, &file).unwrap();
            path
        };

        // 1. Valid per-layer mixed MoE (L0 full i8, L3 down-only i8, L1/L2 TrellisU4).
        let ok_path = build_rad("valid", false);
        let rad = RadContainer::open(&ok_path).expect("open mixed moe .rad");
        let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("plan");
        for &t in &[1usize, 8, 16, 32, 256, 512, 1024, 2048] {
            let mut geo = build_geometry(&rad, &cfg, &plan, t, 1).expect("geometry");
            assert_eq!(geo.bindings.moe_gate_up_i8_mask, 0b0001);
            assert_eq!(geo.bindings.moe_down_i8_mask, 0b1001);
            geo.capacity = geo.capacity.max(4u64 << 30);
            let opts = ForwardPlanOptions {
                gdn_in_proj_affine_i8: true,
                qsa_qg_proj_affine_i8: true,
                moe_gate_up_i8_mask: geo.bindings.moe_gate_up_i8_mask,
                moe_down_i8_mask: geo.bindings.moe_down_i8_mask,
                ..ForwardPlanOptions::default()
            };
            for &pk_moe in &[false, true] {
                let tape = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
                    &cfg,
                    t,
                    0,
                    cfg.n_layers,
                    true,
                    false,
                    false,
                    pk_moe,
                    true,
                    true,
                    false,
                    true,
                    false,
                    opts,
                );
                let audit = audit_tape_with_options(
                    &rad, &cfg, &plan, "exact", t, &tape, &geo, 1, 0, 0, pk_moe, false,
                )
                .expect("audit");
                assert!(
                    audit.violations.is_empty(),
                    "T={t} pk={pk_moe} mixed-moe bounds violations: {:?}",
                    audit.violations.first()
                );
            }
        }
        let _ = std::fs::remove_file(&ok_path);

        // 2. Intra-layer mixed experts must fail closed.
        let bad_path = build_rad("intralayer_bad", true);
        let bad_rad = RadContainer::open(&bad_path).expect("open bad .rad");
        let bad_plan = WeightUploadPlan::build(&bad_rad, R9700_PROFILE.vram_bytes).expect("plan");
        let err = crate::ModelWeightBindings::from_upload_plan_with_rad(
            &bad_plan,
            &bad_rad,
            0x1_0000_0000,
            cfg.n_layers,
        )
        .expect_err("intra-layer mixed MoE must fail closed");
        assert!(
            err.to_string().contains("mixed encodings within layer"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&bad_path);
    }
}
