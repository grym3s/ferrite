//! `DecodeGraphPlan::compile` — the exact ordered `KernelStep` tape for one
//! decode step: PLE host-RAM prefetch/inject, all 40 trunk layers (GDN /
//! QSA schedule), LM head, the 5-layer DFlash2 context/query/couple-verify
//! block, and `ferrite_step_advance_v1`, with exact dispatch counts.
//!
//! Wave 8 Slice B adds [`DecodeGraphOptions`] +
//! [`DecodeGraphPlan::compile_with_options`]: the same 212-launch tape with
//! the Wave 6/7 zero-spill WMMA kernels swapped in for the MoE pair (and
//! the w4 LM head selected). `compile` keeps its exact scalar behaviour.
//!
//! Unfused baseline launch model (one assumption per row):
//! - HC chain per layer = 3 launches (`hc_read` -> `rmsnorm` -> `had_quant`,
//!   `kernels/hip/gfx1201/ferrite_hc_norm_quant.hip:4-5`) -> ferrite fuses
//!   them into `ferrite_hc_read_rmsnorm_had_i8` (1 launch): -2 per layer.
//! - MoE per layer = 3 launches (`gate_up`, `gated_had_quant_i8g`, down;
//!   `ferrite_moe_iqr_fused.hip:4` "Eliminates 40 separate gated_had_quant_i8g
//!   launches ... per step") -> ferrite fuses gate_up+SiLU+FWHT+quant
//!   into `ferrite_moe_iqr_gate_up_silu_had_i8` and keeps `ferrite_moe_w4nl_down_i8`
//!   (2 launches): -1 per layer.
//! - QSA attention per QSA layer = 2 launches (unchained
//!   `attn_decode`, `ferrite_attn_qsa_decode.hip:3-5`) -> 1 fused chained kernel:
//!   -1 per QSA layer (10). GDN attention is 1:1 (`ferrite_gdn_recurrent.hip`).

use serde::Serialize;

use crate::model::{LayerKind, Qwen4ModelConfig};

/// One ordered kernel dispatch (or host/H2D step) on the decode tape.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct KernelStep {
    /// Position in the plan (0-based).
    pub ordinal: usize,
    /// Manifest kernel name (`ferrite_kernels::GFX1201_BUNDLES`), or a
    /// `*_host`/`*_h2d` name for the PLE host-RAM prefetch and the
    /// Layer-2 injection H2D copy (not GPU dispatches).
    pub kernel: &'static str,
    pub phase: PlanPhase,
    /// Trunk layer index for per-layer phases; `None` for global phases.
    pub layer: Option<usize>,
    /// Ferrite v0.3 Tier 2 (live): the `lora_side_branch` descriptor-slot
    /// index for a `LoraSideBranch` step (`None` on every other phase).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_slot: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum PlanPhase {
    /// PLE n-gram row prefetch in host RAM (DFlash2 drafter hints).
    PlePrefetch,
    /// Layer-2 PLE injection vector H2D (<= 320 KB, behind Layer 0).
    PleInjectH2d,
    /// Fused HC read + RMSNorm + FWHT-128 + int8 quantize.
    HcRead,
    /// GDN input projection: normalized i8 activations -> q/k/v BF16 via
    /// `ferrite_dense_i8_proj_bf16` over `ssm_inz` (Wave 16 full trunk).
    GdnInProj,
    /// Causal width-4 depthwise conv1d + SiLU over `ssm_conv1d`
    /// (`ferrite_gdn_conv1d_silu`, Wave 16 full trunk).
    GdnConv1d,
    /// GDN recurrent K=128/V=128 update.
    GdnRecurrent,
    /// GDN output projection: recurrent output -> hidden via
    /// `ferrite_dense_i8_proj_bf16` over `ssm_out` (Wave 16 full trunk).
    GdnOutProj,
    /// QSA q/gate/k/v projection via `ferrite_dense_i8_proj_bf16` over
    /// `attn_qg` / `attn_k` / `attn_v` (Wave 16 full trunk).
    QsaQkvProj,
    /// Q/K RMSNorm + partial NeoX RoPE + paged INT8 KV store
    /// (`ferrite_qknorm_rope_kv_store_i8`, Wave 16 full trunk).
    QsaQkNormRopeKv,
    /// QSA paged decode attention (fused output gate + FWHT + int8).
    QsaAttention,
    /// QSA output projection via `ferrite_dense_i8_proj_bf16` over
    /// `attn_output` (Wave 16 full trunk).
    QsaOutProj,
    /// Fold the attention branch output back into the 4-branch HC residual
    /// (`ferrite_hc_write_residual`, `attn_hc_up` / `attn_hc_down`, Wave 16).
    HcWriteAttn,
    /// Read the 4-branch HC residual + RMSNorm + FWHT-128 + i8 quant for
    /// the FFN block (`ferrite_hc_read_rmsnorm_had_i8`, `ffn_hc_inject` /
    /// `ffn_hc_norm`, Wave 16 full trunk).
    HcReadFfn,
    /// MoE top-8 router over 256 experts.
    Router,
    /// Fused IQR MoE gate_up + SiLU + FWHT + int8.
    MoeGateUp,
    /// w4nl MoE down projection.
    MoeDown,
    /// Fused shared-expert gate_up + SiLU + fractional gate + FWHT
    /// (`ferrite_shexp_i8_gate_up_silu_had`, `shared_exp_w` + `ffn_gate_shexp`,
    /// Wave 16 full trunk).
    SharedExpGateUp,
    /// Shared-expert down projection (`ferrite_dense_bf16_proj` over
    /// `ffn_down_shexp`, Wave 16 full trunk).
    SharedExpDown,
    /// Fold the MoE + shared-expert f32 accumulators back into the 4-branch HC
    /// residual (`ferrite_hc_write_residual_f32`, `ffn_hc_up` / `ffn_hc_down`,
    /// Wave 16/17 full trunk).
    HcWriteFfn,
    /// Final 4-branch HC collapse + RMSNorm + FWHT + i8 quant before the
    /// LM head (`ferrite_hc_read_rmsnorm_had_i8` with `output_hc_up` /
    /// `output_hc_norm`, Wave 16 full trunk).
    FinalNorm,
    /// LM head logits.
    LmHead,
    /// DFlash2 multi-layer hidden-state tap gather.
    DflashTapGather,
    /// DFlash2 context pass.
    DflashContext,
    /// DFlash2 draft query pass.
    DflashQuery,
    /// DFlash2 coupled verify + rejection sampler.
    DflashCoupleVerify,
    /// On-card step advance (acceptance, parity flip, seq_pos).
    StepAdvance,
    // -- Wave 24B: the exact-trunk tape phases (build_exact_trunk). The
    // arg packing lives in `gfx1201_backend::pack_exact_args`; these
    // phases carry the per-step identity (kernel name + layer + the
    // packer-derived token index) and switch the exact packer only. --
    /// Exact HC read (attn/GDN/QSA block): grouped RMSNorm -> down +
    /// inject gates -> gated mix + quant (`do_fwht = 1`).
    ExactHcRead,
    /// Exact HC read for the FFN block (the `ffn_hc_*` planes).
    ExactHcReadFfn,
    /// Exact GDN TrellisU5 input projection (`ssm_inz` -> q|k|v|z).
    ExactGdnInProj,
    /// Exact GDN a/b gate projection (`dense_bf16_proj` over `ssm_ab`).
    ExactGdnAbProj,
    /// Exact causal width-4 conv1d + SiLU (per-token launches at T > 1).
    ExactGdnConv,
    /// Exact GDN recurrent delta rule (one launch; `ctrl batch_tokens`).
    ExactGdnRecurrent,
    /// Exact GDN gated-norm + Hadamard epilogue (per-token at T > 1).
    ExactGdnNormGate,
    /// Exact GDN output projection (`ssm_out` -> hidden).
    ExactGdnOutProj,
    /// Exact QSA TrellisU5 q|gate projection (`attn_qg`).
    ExactQsaQgProj,
    /// Exact QSA K projection (`attn_k`).
    ExactQsaKProj,
    /// Exact QSA V projection (`attn_v`).
    ExactQsaVProj,
    /// Exact QK-norm + NeoX RoPE + paged i8 KV store.
    ExactQsaQkNormRopeKv,
    /// Wave 86: KV-only last-layer QK-norm + RoPE + paged i8 KV store
    /// (`n_q_heads = 0`, `grid.y = n_kv_heads`) for non-final prefill chunks.
    ExactQsaKvOnlyNormStore,
    /// Wave 86: KV-only last-layer QSA indexer block-key update
    /// (`qsa_qk_proj` + `ferrite_qsa_index_bkey_update_bf16`, skipping score/select).
    ExactQsaIdxKeyOnly,
    /// Exact QSA paged causal attention.
    ExactQsaAttn,
    /// Exact QSA output projection (`attn_output` -> hidden).
    ExactQsaOutProj,
    /// Exact per-token residual write (attention/GDN branch output).
    ExactHcWriteResidual,
    /// Wave 29A: the fused `ferrite_hc_write_residual_tok` +
    /// `ferrite_hc_grouped_rmsnorm_f32` pair (bf16 block output y): ONE
    /// launch updates the 4-branch residual in place with the same single
    /// BF16 rounding, then reduces the sum of squares of the UPDATED
    /// values into the FFN read's `hc_norm_bf16` (bit-exact vs the pair).
    /// Replaces one `(ExactHcWriteResidual -> ExactHcReadFfn rmsnorm)`
    /// pair per layer (-1 launch + -1 full residual HBM round-trip x 40).
    ExactHcWriteAndGroupedRmsnorm,
    /// Exact MoE top-8 router.
    ExactRouter,
    /// Exact TrellisU4 MoE gate_up (`colf = nullptr`).
    ExactMoeGateUp,
    /// Exact TrellisU4 MoE down (`colf = nullptr`). Wave 32B: the kernel
    /// plain-stores its weighted rows into `moe_slot_f32` (zero atomics,
    /// zero zeroing launch); the `_slots` HC writers fold the token's
    /// top_k slot rows in strict ascending order. The Wave 29A
    /// `ExactMoeZero` (`ferrite_zero_f32_buf`) phase is deleted with it.
    ExactMoeDown,
    /// Exact shared-expert sigmoid gate (`ffn_gate_shexp . x`).
    ExactShexpGate,
    /// Wave 50A — the decoupled MoE gate_up epilogue: the L2-resident
    /// fwht128 + symmetric amax/127 quantize over the wide-grid gate_up's
    /// bf16 mid plane (`ferrite_moe_mid_fwht128_quant_i8`, grid (T * top_k, 1),
    /// block 128 = four waves x one 128-column group each). Routed at T = 8
    /// after `..._gate_up_grouped_m16_exact_wg16`.
    ExactMoeGateUpFwq,
    /// Exact shared-expert gate_up + SiLU + Hadamard (shared slot).
    ExactShexpGateUp,
    /// Exact shared-expert down projection (i8 -> f32).
    ExactShexpDown,
    /// Exact per-token f32 residual write (MoE + shared expert).
    ExactHcWriteFfn,
    /// Wave 29A: the fused `ferrite_hc_write_residual_f32_tok` +
    /// `ferrite_hc_grouped_rmsnorm_f32` pair (f32 ya+yb sources, y_b
    /// nullable): ONE launch folds the MoE + shared-expert f32
    /// accumulators into the residual, then reduces the sum of squares of
    /// the UPDATED values into the NEXT read's `hc_norm_bf16` (bit-exact
    /// vs the pair). Emitted at the top of every layer `l >= 2` (the
    /// pair `(layer l-1 ExactHcWriteFfn -> layer l ExactHcRead rmsnorm)`;
    /// layer 1 keeps its standalone rmsnorm because the Layer-1 GPU PLE
    /// seam runs between them) and in the tail (the pair
    /// `(layer 39 ExactHcWriteFfn -> ExactFinalNorm rmsnorm)`): -39
    /// launches + -39 residual HBM round-trips per step.
    ExactHcWriteF32AndGroupedRmsnorm,
    /// Wave 29A: the on-GPU MoE group builder (`ferrite_moe_build_groups_m16`,
    /// T >= 2 only): one 256-thread launch turns the router ids/weights
    /// into the grouped-M16 TrellisU4 descriptors (`grp_exp_ids`,
    /// `grp_counts`, `grp_tok_ids`, `grp_out_slots`, `grp_weights`;
    /// `max_groups = T * 8`), which the grouped gate_up / down pair then
    /// consumes with the fixed `grid.y = max_groups` launch (trailing
    /// count=0 groups exit immediately). Deterministic, no atomics.
    ExactMoeBuildGroups,
    // -- Wave 27A: the Layer-1 GPU PLE seam. The five GPU launches run
    // between layer `ple_layer - 1`'s ExactHcWriteFfn and layer
    // `ple_layer`'s ExactHcRead inside ONE unbroken stream: the CPU
    // `PleNgramGatherer::gather_tokens_bf16` hash + 4 KiB/tok gather and
    // the `ple_e_bf16` H2D upload ([`ExactPleGatherH2d`], a host step) are
    // queued ahead of them, so the seam carries ZERO D2H sync bubble. --
    /// Host step: CPU n-gram gather + `ple_e_bf16` H2D (never dispatched).
    ExactPleGatherH2d,
    /// Register-only FWHT-128 + symmetric per-128 i8 quantize of the
    /// gathered PLE embeddings (`ferrite_ple_fwht_quant_i8`).
    ExactPleQuant,
    /// PLE key projection: `ple_key [8192, 2048]` i8 -> `ple_k_bf16`
    /// (`ferrite_dense_i8_proj_bf16`).
    ExactPleKeyProj,
    /// PLE value projection: `ple_value [2048, 2048]` i8 -> `ple_v_bf16`
    /// (`ferrite_dense_i8_proj_bf16`).
    ExactPleValueProj,
    /// Grouped RMSNorm gate + signed sqrt + sigmoid + `gv` / `gvn` norms
    /// (`ferrite_ple_gate_bf16`).
    ExactPleGate,
    /// Dilated causal depthwise conv + in-place HC-stream injection
    /// (`ferrite_ple_conv_inject_bf16`; rolls the persistent 9-slot conv
    /// history on device).
    ExactPleConvInject,
    /// Exact final HC collapse (`output_hc_*` planes, `do_fwht = 0`).
    ExactFinalNorm,
    /// Exact LM head (i8 GEMV + on-card argmax partials).
    ExactLmHead,
    /// Ferrite v0.3 Tier 2 — LoRA side branch: one
    /// `ferrite_lora_side_branch_v1` dispatch per active adapter module
    /// over the frozen base (VRAM delta). Appended by
    /// `LoraRuntime::extend_plan`; zero steps when idle.
    LoraSideBranch,
}

/// Exact dispatch counts for one compiled plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct DispatchCounts {
    /// Total ordered steps in the plan (GPU launches + PLE host/H2D steps).
    pub total_launches: usize,
    /// Same scope under the unfused baseline model above.
    pub unfused_launches: usize,
    /// `unfused_launches - total_launches`.
    pub saved_launches: usize,
    /// Savings attributable to the fused MoE kernels (1 per layer x 40).
    pub saved_from_fused_moe: usize,
    /// Savings attributable to the fused QSA attention chain (1 per QSA layer x 10).
    pub saved_from_qsa: usize,
    /// Savings attributable to the fused HC read/norm/quant chain (2 per layer x 40).
    pub saved_from_hc_fusion: usize,
}

/// The compiled decode graph: exact ordered kernel tape + dispatch counts.
#[derive(Clone, Debug, Serialize)]
pub struct DecodeGraphPlan {
    pub steps: Vec<KernelStep>,
    pub counts: DispatchCounts,
}

/// Kernel-selection options for one compiled decode plan (Wave 8 Slice B).
///
/// [`Default`] keeps the scalar Wave-5 selection (every option off — the
/// exact plan [`DecodeGraphPlan::compile`] has always emitted).
/// [`DecodeGraphOptions::r9700_fast`] is the live R9700 selection: the
/// zero-spill Wave 6/7 WMMA MoE pair + the w4 LM head, with the FP8 WMMA
/// trunk path only inside the batched-throughput band (`T >= 16`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DecodeGraphOptions {
    /// Route every MoE layer through the Wave 6/7 zero-spill WMMA pair —
    /// `ferrite_wmma_moe_trellis_u4_i8` (4-bit trellis decode -> i8 WMMA
    /// gate_up + fused SiLU) and `ferrite_wmma_moe_w4nl_down_i8` (bit-exact
    /// FP8 E4M3 w4nl down-projection) — instead of the scalar IQR kernels.
    /// The launch count is unchanged (212): the pair replaces the scalar
    /// MoE kernels one-for-one.
    pub use_wmma_moe: bool,
    /// Enable the persistent 64-CU FP8 WMMA trunk projection
    /// (`ferrite_wmma_fp8_gemm_64cu`, the c8-c64 batched-throughput path of
    /// `ferrite_wmma_fp8_gemm.hip`). The plan records the selection; the live
    /// backend resolves the FP8 planes and grid geometry when it is on.
    pub use_fp8_trunk_wmma: bool,
    /// Select the w4nl 4-bit LM head (`ferrite_lm_head_w4_vocab`) instead of
    /// the i8 GEMV + on-card argmax head (`ferrite_lm_head_i8_argmax`).
    pub use_w4_lm_head: bool,
    /// Route every MoE layer through the Wave 12 M=16 grouped-expert WMMA
    /// pair — `ferrite_wmma_moe_trellis_grouped_m16` (4-bit trellis decode ->
    /// i8 WMMA gate_up + fused SiLU, one expert decoded per <= 16-token
    /// group) and `ferrite_wmma_moe_w4nl_down_grouped_m16` (bit-exact FP8
    /// E4M3 w4nl down-projection, weighted atomicAdd epilogue) — instead
    /// of the per-slot Wave 6/7 pair. Implies `use_wmma_moe`; the launch
    /// count is unchanged (212): the pair replaces the MoE kernels
    /// one-for-one.
    pub use_grouped_m16_moe: bool,
}

impl DecodeGraphOptions {
    /// The live R9700 fast selection: WMMA MoE + w4 LM head always on;
    /// the FP8 WMMA trunk path only from `batch_tokens >= 16` up (the
    /// Wave 6 c8-c64 batched-throughput band — below it the scalar trunk
    /// path wins on wall-clock, AGENTS.md §2.5).
    pub fn r9700_fast(batch_tokens: u32) -> Self {
        Self {
            use_wmma_moe: true,
            use_fp8_trunk_wmma: batch_tokens >= 16,
            use_w4_lm_head: true,
            use_grouped_m16_moe: false,
        }
    }

    /// Wave 13 batched selection: `r9700_fast` plus the M=16 grouped-expert
    /// WMMA MoE pair from `batch_tokens >= 4` up. Below the band (T = 1)
    /// the per-slot Wave 6/7 WMMA pair stays — one token's 8 routed slots
    /// fill half an M=16 tile, so grouping cannot pay there. `r9700_fast`
    /// itself is untouched: the live backend's `r9700_fast(16)` tests keep
    /// asserting the per-slot pair's exact names and grid dims.
    pub fn r9700_batched_m16(batch_tokens: u32) -> Self {
        Self {
            use_grouped_m16_moe: batch_tokens >= 4,
            ..Self::r9700_fast(batch_tokens)
        }
    }
}

/// Wave 92 opt-in MoE kernel-selection flags for exact-trunk forward plans.
///
/// [`Default`] keeps both flags `false` for clean A/B triage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ForwardPlanOptions {
    /// Route `T <= 16` persistent single-launch MoE through
    /// `ferrite_w92_pk_moe_u4_lowt` (takes precedence over `ferrite_pk_moe_u4_t8`).
    pub use_w92_pk_moe_lowt: bool,
    /// Route non-persistent `T < 64` MoE dotrun kernels through
    /// `ferrite_w92_moe_dotrun_gate_up` and `ferrite_w92_moe_dotrun_down`.
    pub use_w92_moe_prefetch: bool,
    /// Dispatch `PlanPhase::ExactGdnInProj` (`blk.*.ssm_inz.weight`) through
    /// dense `AffineI8Bf16` kernels instead of `TrellisU5`.
    pub gdn_in_proj_affine_i8: bool,
    /// Dispatch `PlanPhase::ExactQsaQgProj` (`blk.*.attn_qg.weight`) through
    /// dense `AffineI8Bf16` kernels instead of `TrellisU5`.
    pub qsa_qg_proj_affine_i8: bool,
    /// Per-layer bitmask (`bit l` set) routing `ExactMoeGateUp` through
    /// `AffineI8Bf16` grouped WMMA kernels instead of `TrellisU4`.
    pub moe_gate_up_i8_mask: u64,
    /// Per-layer bitmask (`bit l` set) routing `ExactMoeDown` through
    /// `AffineI8Bf16` grouped WMMA kernels instead of `TrellisU4`.
    pub moe_down_i8_mask: u64,
}

impl DecodeGraphPlan {
    /// Compile the one-step decode plan for `cfg` (the scalar Wave-5
    /// selection; kept 100% backwards compatible).
    ///
    /// `use_4bit_lm_head` selects the int4 LM head variant (a kernel-name
    /// detail; the dispatch count is unchanged). DFlash2 steps are emitted
    /// only when `cfg.dflash2_layers > 0`.
    pub fn compile(cfg: &Qwen4ModelConfig, batch_t: usize, use_4bit_lm_head: bool) -> Self {
        Self::compile_inner(
            cfg,
            batch_t,
            DecodeGraphOptions {
                use_w4_lm_head: use_4bit_lm_head,
                ..DecodeGraphOptions::default()
            },
            true,
        )
    }

    /// Compile the one-step decode plan with explicit kernel-selection
    /// options (Wave 8 Slice B). On the pinned Qwen4-35B-A3B geometry every
    /// option combination compiles the same 212-launch tape: the WMMA MoE
    /// pair replaces the scalar MoE kernels one-for-one and the w4 LM head
    /// is a kernel-name swap.
    pub fn compile_with_options(cfg: &Qwen4ModelConfig, opts: DecodeGraphOptions) -> Self {
        Self::compile_inner(cfg, 1, opts, false)
    }

    /// Compile the mathematically complete 40-layer Qwen4-35B-A3B decode
    /// graph (Wave 16 Slice A): every already-verified kernel and
    /// `ModelWeightBindings` plane wired into one end-to-end forward pass.
    ///
    /// Tape: `PlePrefetch`, then per trunk layer
    /// (`n_layers = 40`, 13 steps each):
    /// - GDN layer (30): `HcRead` -> `GdnInProj` (`ssm_inz`) ->
    ///   `GdnConv1d` (`ssm_conv1d`) -> `GdnRecurrent` -> `GdnOutProj`
    ///   (`ssm_out`) -> `HcWriteAttn` -> `HcReadFfn` -> `Router` ->
    ///   `MoeGateUp` -> `MoeDown` -> `SharedExpGateUp` -> `SharedExpDown`
    ///   -> `HcWriteFfn`
    /// - QSA layer (10): `HcRead` -> `QsaQkvProj` (`attn_qg` / `attn_k` /
    ///   `attn_v`) -> `QsaQkNormRopeKv` -> `QsaAttention` -> `QsaOutProj`
    ///   (`attn_output`) -> `HcWriteAttn` -> `HcReadFfn` -> `Router` ->
    ///   `MoeGateUp` -> `MoeDown` -> `SharedExpGateUp` -> `SharedExpDown`
    ///   -> `HcWriteFfn`
    /// with `PleInjectH2d` after layer `cfg.ple_layer`. Then `FinalNorm`
    /// (output HC collapse) -> `LmHead` -> the optional DFlash2 block ->
    /// `StepAdvance`.
    ///
    /// Exact step count on the pinned geometry:
    /// `1 + 40 * 13 + 1 + 1 + 1 + (dflash2_layers + 3) + 1` = 533 with
    /// DFlash2 (5 layers), 525 without. The MoE pair and the LM head
    /// follow the same [`DecodeGraphOptions`] kernel selection as
    /// [`DecodeGraphPlan::compile_with_options`].
    pub fn compile_full_trunk(cfg: &Qwen4ModelConfig, opts: DecodeGraphOptions) -> Self {
        let (lm, moe_gate_up, moe_down) = trunk_kernel_names(&opts, false);
        let mut steps: Vec<KernelStep> = Vec::with_capacity(cfg.n_layers * 13 + 16);
        push_step(&mut steps, "ple_prefetch_host", PlanPhase::PlePrefetch, None);
        for layer in 0..cfg.n_layers {
            push_step(&mut steps, "ferrite_hc_read_rmsnorm_had_i8", PlanPhase::HcRead, Some(layer));
            match cfg.layer_kind(layer) {
                LayerKind::Gdn => {
                    push_step(&mut steps, "ferrite_dense_i8_proj_bf16", PlanPhase::GdnInProj, Some(layer));
                    push_step(&mut steps, "ferrite_gdn_conv1d_silu", PlanPhase::GdnConv1d, Some(layer));
                    push_step(
                        &mut steps,
                        "ferrite_gdn_recurrent_k128_v128",
                        PlanPhase::GdnRecurrent,
                        Some(layer),
                    );
                    push_step(&mut steps, "ferrite_dense_i8_proj_bf16", PlanPhase::GdnOutProj, Some(layer));
                }
                LayerKind::Qsa => {
                    push_step(&mut steps, "ferrite_dense_i8_proj_bf16", PlanPhase::QsaQkvProj, Some(layer));
                    push_step(
                        &mut steps,
                        "ferrite_qknorm_rope_kv_store_i8",
                        PlanPhase::QsaQkNormRopeKv,
                        Some(layer),
                    );
                    push_step(
                        &mut steps,
                        "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8",
                        PlanPhase::QsaAttention,
                        Some(layer),
                    );
                    push_step(&mut steps, "ferrite_dense_i8_proj_bf16", PlanPhase::QsaOutProj, Some(layer));
                }
            }
            push_step(&mut steps, "ferrite_hc_write_residual", PlanPhase::HcWriteAttn, Some(layer));
            push_step(&mut steps, "ferrite_hc_read_rmsnorm_had_i8", PlanPhase::HcReadFfn, Some(layer));
            push_step(&mut steps, "ferrite_router_topk8_fused", PlanPhase::Router, Some(layer));
            push_step(&mut steps, moe_gate_up, PlanPhase::MoeGateUp, Some(layer));
            push_step(&mut steps, moe_down, PlanPhase::MoeDown, Some(layer));
            push_step(
                &mut steps,
                "ferrite_shexp_i8_gate_up_silu_had",
                PlanPhase::SharedExpGateUp,
                Some(layer),
            );
            push_step(&mut steps, "ferrite_dense_bf16_proj", PlanPhase::SharedExpDown, Some(layer));
            push_step(&mut steps, "ferrite_hc_write_residual_f32", PlanPhase::HcWriteFfn, Some(layer));
            // Layer 1: the PLE Layer-2 injection vector H2D (<= 320 KB),
            // overlapped behind Layer 0 per ADR 0002.
            if layer == cfg.ple_layer {
                push_step(&mut steps, "ple_inject_h2d", PlanPhase::PleInjectH2d, Some(layer));
            }
        }
        // Final 4-branch HC collapse + RMSNorm + FWHT + i8 quant, then the
        // LM head reads the collapsed i8 activations.
        push_step(&mut steps, "ferrite_hc_read_rmsnorm_had_i8", PlanPhase::FinalNorm, None);
        push_step(&mut steps, lm, PlanPhase::LmHead, None);
        if cfg.dflash2_layers > 0 {
            for _ in 0..cfg.dflash2_layers {
                push_step(&mut steps, "ferrite_dflash2_tap_gather", PlanPhase::DflashTapGather, None);
            }
            push_step(&mut steps, "dflash2_context_host", PlanPhase::DflashContext, None);
            push_step(&mut steps, "dflash2_query_host", PlanPhase::DflashQuery, None);
            push_step(&mut steps, "ferrite_dflash2_couple_verify", PlanPhase::DflashCoupleVerify, None);
        }
        push_step(&mut steps, "ferrite_step_advance_v1", PlanPhase::StepAdvance, None);
        let counts = compile_counts(cfg, steps.len());
        Self { steps, counts }
    }

    /// Wave 24B — the COMPLETE exact 40-layer Qwen4-35B-A3B decode tape
    /// for `batch_t` tokens: the unfused kernel chain over
    /// the real container's TrellisU4/TrellisU5 device streams, with the
    /// Layer-1 PLE seam on the tape since Wave 27A (1 host gather step +
    /// 5 GPU launches at the top of the `ple_layer` range, between layer
    /// `ple_layer - 1`'s ExactHcWriteFfn and layer `ple_layer`'s
    /// ExactHcRead — one unbroken stream, zero D2H sync bubble).
    ///
    /// Per layer (19 GPU launches at any T):
    /// - HC read x2 blocks: `ferrite_hc_grouped_rmsnorm_f32` ->
    ///   `ferrite_hc_down_inj_fp8` -> `ferrite_hc_up_mix_quant_i8` (attn/GDN/QSA
    ///   read `do_fwht = 1`, FFN read `do_fwht = 1`);
    /// - GDN layer (30): TrellisU5 in-proj -> a/b proj -> conv1d SiLU
    ///   exact -> recurrent exact -> gated-norm Hadamard -> out proj ->
    ///   per-token residual write;
    /// - QSA layer (10): TrellisU5 q|gate proj -> K proj -> V proj ->
    ///   qknorm RoPE KV store exact -> paged attention exact -> out proj
    ///   -> per-token residual write;
    /// - FFN: router -> TrellisU4 gate_up exact -> TrellisU4 down exact
    ///   (Wave 32B: the down kernel plain-stores its weighted rows into
    ///   `moe_slot_f32`; the `_slots` HC writers fold the slots — the Wave
    ///   29A `ferrite_zero_f32_buf` accumulator zeroing launch is deleted) ->
    ///   shared-expert sigmoid gate -> shared gate_up SiLU Hadamard ->
    ///   shared down f32 -> per-token f32 residual write.
    ///
    /// Tail (`include_tail`): final HC collapse (3 kernels, `do_fwht = 0`)
    /// + `ferrite_lm_head_i8_argmax`.
    ///
    /// At `T > 1` the conv and gated-norm stages launch PER TOKEN (the
    /// `qkv_bf16` row pitch is 12288 while the kernels read 8192/4096
    /// contiguous rows), so the tape carries `T` steps of each and the
    /// packer derives the token index by position. Step counts:
    /// `build_exact_trunk(cfg, 1)` = 6 PLE seam steps (1 host + 5 GPU)
    /// + 40 * 21 layer steps + 4 tail = 850 steps (849 GPU launches);
    /// a range covers its layers + the tail when included.
    pub fn build_exact_trunk(cfg: &Qwen4ModelConfig, batch_t: usize) -> Self {
        Self::build_exact_trunk_range(cfg, batch_t, 0, cfg.n_layers, true)
    }

    /// Wave 24B — the exact trunk over the layer range
    /// `[layer_start, layer_end)`, with the tail (final HC collapse +
    /// LM head) when `include_tail`. The backend runs layer 0 as Stage 0
    /// (PLE seam) and `[1, n_layers)` + tail as Stage 1.
    ///
    /// Wave 29A — the fused HC-write + grouped-RMSNorm tape:
    /// - every `(ExactHcWriteResidual -> ExactHcReadFfn rmsnorm)` pair
    ///   (40 layers) collapses into ONE `ferrite_hc_write_and_grouped_rmsnorm`
    ///   launch (the residual write + the FFN read's grouped RMSNorm);
    /// - every `(ExactHcWriteFfn -> next layer ExactHcRead rmsnorm)` pair
    ///   collapses into ONE `ferrite_hc_write_f32_and_grouped_rmsnorm` launch,
    ///   EXCEPT layer 0's write (the Layer-1 GPU PLE seam runs between it
    ///   and layer 1's read) — the fused step is emitted at the TOP of
    ///   every layer `l >= 2` iteration (it carries layer `l`'s read
    ///   identity and consumes layer `l-1`'s write planes), and the tail's
    ///   `ExactFinalNorm` rmsnorm fuses with layer 39's write. Layer 1's
    ///   read keeps its standalone `ferrite_hc_grouped_rmsnorm_f32`.
    ///   Total: -79 launches + -79 full residual HBM round-trips per
    ///   step, bit-exact 0.0 vs the unfused pair (Wave 27B parity).
    /// - `batch_t >= 2` routes the MoE through the on-GPU group builder +
    ///   the grouped-M16 TrellisU4 pair (`ferrite_moe_build_groups_m16` ->
    ///   `ferrite_moe_trellis_u4_gate_up_grouped_m16_exact` ->
    ///   `ferrite_zero_f32_buf` -> `ferrite_moe_trellis_u4_down_grouped_m16_exact`,
    ///   +1 builder launch per layer); `batch_t == 1` keeps the M=1 exact
    ///   pair (no cross-token expert sharing at one token).
    pub fn build_exact_trunk_range(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            false,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 86: [`build_exact_trunk_range`](Self::build_exact_trunk_range) with
    /// optional Layer-39 `kv_only_last_layer` pruning on non-final prefill chunks
    /// (`!include_tail`): keeps Layer-39 K/V store + QSA indexer key update while
    /// skipping Layer-39 Q-proj, attention, out-proj, MoE, and FFN.
    pub fn build_exact_trunk_range_with_kv_only(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        kv_only_last_layer: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            false,
            hc_pf2_default(),
            moe_w84_default(),
            kv_only_last_layer,
        )
    }

    /// Wave 75D: [`build_exact_trunk_range`](Self::build_exact_trunk_range)
    /// with optional persistent single-launch MoE tail (`ferrite_pk_moe_u4_t8`
    /// when `pk_moe && batch_t <= 16`).
    pub fn build_exact_trunk_range_with_pk_moe(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            pk_moe,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 84: [`build_exact_trunk_range`](Self::build_exact_trunk_range) with
    /// explicit `pk_moe`, `hc_pf2`, and `moe_w84` runtime toggles.
    #[allow(clippy::too_many_arguments)]
    pub fn build_exact_trunk_range_with_options(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            false,
            false,
            pk_moe,
            hc_pf2,
            moe_w84,
            false,
        )
    }

    /// Wave 32A — the SPECULATIVE exact trunk tape for the DFlash2 verify
    /// step (`batch_t = DF_BLOCK = 8`, chain mode). Identical to
    /// [`build_exact_trunk_range`](Self::build_exact_trunk_range) except:
    /// - after every layer in `{20, 24, 28, 32, 36}`'s `ExactHcRead`
    ///   up-mix (the layer AFTER each tap layer `[19, 23, 27, 31, 35]`,
    ///   whose normed block input `hc_x_bf16` IS that tap's row per the
    ///   verified DFlash2 tap contract), one
    ///   `ferrite_dflash2_tap_gather` step copies the `T` rows into the tap
    ///   column slice of `dfsrc_taps [T, 5 * hidden]` (tap index derived
    ///   from the layer);
    /// - `ExactGdnRecurrent` routes to `ferrite_gdn_recurrent_exact_spec`, the
    ///   bit-identical body that also stores post-token state snapshots
    ///   for lossless rollback (the packer passes the snapshot plane, or
    ///   null when the backend has no spec snapshots bound).
    /// - Wave 34A: `ExactGdnConv` is ONE `ferrite_gdn_conv1d_silu_exact_spec`
    ///   launch per GDN layer (`t_count = batch_t` tokens, the qkv_width
    ///   row pitch, and the per-token history snapshots inside the kernel)
    ///   — the per-token launches collapse from t to 1 (240 -> 30 per
    ///   T = 8 verify step). The plain chain tape keeps per-token conv.
    /// The non-spec tape stays byte-identical (zero churn for every
    /// existing test).
    pub fn build_exact_trunk_spec(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            true,
            false,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 75D: [`build_exact_trunk_spec`](Self::build_exact_trunk_spec)
    /// with optional persistent single-launch MoE tail (`pk_moe`).
    pub fn build_exact_trunk_spec_with_pk_moe(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            true,
            pk_moe,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 84: [`build_exact_trunk_spec`](Self::build_exact_trunk_spec) with
    /// explicit `pk_moe`, `hc_pf2`, and `moe_w84` runtime toggles.
    #[allow(clippy::too_many_arguments)]
    pub fn build_exact_trunk_spec_with_options(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            true,
            pk_moe,
            hc_pf2,
            moe_w84,
            false,
        )
    }

    /// Wave 41C — the DFlash2 PREFILL tape: tap capture ON, anchor-replay
    /// OFF. The prefill chunks must still fill `dfsrc_taps` for the drafter
    /// window ingest, but the GDN recurrent / conv run the plain in-place
    /// kernels so the prompt commits `gdn_state_all` / `gdn_conv_state_all`
    /// directly (the Wave 40A anchor-replay spec recurrent writes ZERO
    /// state and relies on `restore_spec_state`, which prefill never calls).
    pub fn build_exact_trunk_prefill_capture(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            false,
            false,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 75D: [`build_exact_trunk_prefill_capture`](Self::build_exact_trunk_prefill_capture)
    /// with optional persistent single-launch MoE tail (`pk_moe`).
    pub fn build_exact_trunk_prefill_capture_with_pk_moe(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            false,
            pk_moe,
            hc_pf2_default(),
            moe_w84_default(),
            false,
        )
    }

    /// Wave 84: [`build_exact_trunk_prefill_capture`](Self::build_exact_trunk_prefill_capture)
    /// with explicit `pk_moe`, `hc_pf2`, and `moe_w84` runtime toggles.
    #[allow(clippy::too_many_arguments)]
    pub fn build_exact_trunk_prefill_capture_with_options(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
    ) -> Self {
        Self::build_exact_trunk_inner(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            true,
            false,
            pk_moe,
            hc_pf2,
            moe_w84,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_exact_trunk_inner(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        dflash_taps: bool,
        spec_anchor: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
        kv_only_last_layer: bool,
    ) -> Self {
        Self::build_exact_trunk_inner_with_nonorm(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            dflash_taps,
            spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            kv_only_last_layer,
            hc_nonorm_default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_exact_trunk_inner_with_nonorm(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        dflash_taps: bool,
        spec_anchor: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
        kv_only_last_layer: bool,
        hc_nonorm: bool,
    ) -> Self {
        Self::build_exact_trunk_inner_with_nonorm_and_screened(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            dflash_taps,
            spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            kv_only_last_layer,
            hc_nonorm,
            lm_head_screened_default(),
        )
    }

    /// Wave 89: [`build_exact_trunk_inner_with_nonorm`](Self::build_exact_trunk_inner_with_nonorm)
    /// with an explicit `lm_head_screened` toggle so `Gfx1201LiveBackend` can
    /// switch between screened and scalar LM head per request without reading
    /// `FERRITE_LM_HEAD_SCREENED` from the environment on every plan build.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_exact_trunk_inner_with_nonorm_and_screened(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        dflash_taps: bool,
        spec_anchor: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
        kv_only_last_layer: bool,
        hc_nonorm: bool,
        lm_head_screened: bool,
    ) -> Self {
        Self::build_exact_trunk_inner_with_w92(
            cfg,
            batch_t,
            layer_start,
            layer_end,
            include_tail,
            dflash_taps,
            spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            kv_only_last_layer,
            hc_nonorm,
            lm_head_screened,
            ForwardPlanOptions {
                use_w92_pk_moe_lowt: w92_pk_moe_lowt_default(),
                use_w92_moe_prefetch: w92_moe_prefetch_default(),
                ..ForwardPlanOptions::default()
            },
        )
    }

    /// Wave 92: [`build_exact_trunk_inner_with_nonorm_and_screened`](Self::build_exact_trunk_inner_with_nonorm_and_screened)
    /// with explicit [`ForwardPlanOptions`] opt-in MoE routing flags.
    #[allow(clippy::too_many_arguments)]
    pub fn build_exact_trunk_inner_with_w92(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        dflash_taps: bool,
        spec_anchor: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
        kv_only_last_layer: bool,
        hc_nonorm: bool,
        lm_head_screened: bool,
        w92_opts: ForwardPlanOptions,
    ) -> Self {
        let t = batch_t.max(1);
        let grouped = t >= 2;
        // Wave 65B: upload_weights repacks ALL MoE gate_up and down codes
        // in-place into the 1024-byte unit-tiled layout, so EVERY exact
        // trunk width (T=1, T=2..8, T=16, T=32, prefill, plain and spec)
        // routes through the unit-tiled dot_run/WMMA grouped chain
        // (`ferrite_w65_moe_dotrun_gate_up` -> `ferrite_moe_mid_fwht128_quant_i8` ->
        // `ferrite_w65_moe_dotrun_down`).
        let moe_grouped = true;
        let use_w92_pk_lowt = moe_grouped && w92_opts.use_w92_pk_moe_lowt && t <= 16;
        let use_pk_moe = use_w92_pk_lowt || (moe_grouped && pk_moe && t <= 16);
        // Wave 30A: at T >= 2 the five dense-trunk phases + the LM head
        // route to the batched weight-sharing companions (each weight row
        // read ONCE per <= 8-token tile, `grid.y = ceil(T / 8)`). T = 1
        // keeps the single-token kernels so the decode latency cannot
        // regress; every companion is bit-exact (0.000e0) vs its twin.
        let batched = grouped;
        // Wave 37A A/B verdict (w37a_probe, live R9700, 4 runs): the WMMA
        // twin wins the raw T = 16 kernel race (1.10-1.54x vs the TT = 16
        // scalar twin), but the Wave 37B live head-to-head benchmark caught
        // two regressions: its 7.69e-3 BF16 rounding error flips the c=16
        // token-5 parity cell (breaking the 32/32 exact character-for-
        // character parity with the exact reference), and live c=16 slows to
        // 536.57 tok/s (29.8 ms) vs the bit-exact twin's 547.29 tok/s
        // (29.2 ms). Wave 37B therefore RESTORES the bit-exact (0.000e0)
        // TT = 16 twin for the T > 8 route; the WMMA twin stays compiled
        // and parity-tested in the bundle + ferrite_dense_batched_parity. The
        // 4-wave kernel keeps T = 2..8 — the 8-wave split-K grouped gate_up
        // (_8w below) measured neutral-to-worse once its CORRECT reduction
        // layout landed (29.6 KiB LDS costs a block/CU of occupancy).
        // Wave 38A: the unified EXACT INT8 WMMA kernel serves EVERY batched
        // width (T = 2..16 in ONE grid.y = ceil(T/16) pass). Its i8 WMMA
        // operands are exact by construction — zero BF16 conversion (the
        // Wave 37A BF16 twin's 7.69e-3 rounding flipped the c=16 token-5
        // parity cell) and |sum| <= 128*126*127 = 2,048,256 << 2^31, so the
        // int32 partials never overflow or round; the scales fold once per
        // 128-K group in the scalar twin's order. ferrite_dense_batched_parity
        // gates the accuracy vs the scalar t16 output (<= 1e-4, BF16
        // 1-ulp flips reported) and w37a_probe gates the adjacent A/B speed
        // at T = 4, 8, 16. The scalar `_batched`/`_batched_t16` twins stay
        // compiled and parity-tested.
        // Wave 55A: at T > 16 the two T_TILE=16 weight-bound kernels route
        // to their dual-M-tile (T_TILE = 32) twins — grid.y = ceil(T/32) =
        // 1 at T = 32, so the trellis codes plane / the 508 MB vocab plane
        // are read ONCE per step instead of twice (the Wave 54A T=32
        // profile rows: ssm_inz 111.0 us, attn_qg 75.4 us, lm_head 2117.3
        // us at grid.y = 2). The w55a_probe adjacent A/B gates each route
        // (B/A <= 0.85, 0 diffs, 0 spills); the losers stay registered.
        // Wave 67A: upload_weights repacks ssm_inz and attn_qg codes in-place
        // into the 1280-byte unit-tiled layout, so EVERY exact trunk width
        // (T >= 1) routes through the Wave 66A SWAR WMMA kernels:
        // `ferrite_w66_trellis_u5_wmma` for T <= 16 (including T=1) and
        // `ferrite_w66_trellis_u5_wmma_t32` for T > 16.
        let w88_hc_fold = t >= 1536 && w88_hc_fold_default();
        let w88_moe_gu = w88_moe_gu_default();
        let w88_moe_nt = w88_moe_nt_default();
        let w88_moe_dn_nt = w88_moe_dn_nt_default();
        let w88_dense_t128 = w88_dense_t128_default();
        let w88_wy_v4 = w88_wy_v4_default();
        let w90_router_split = w90_router_split_default();
        let w90_gdn_fp16snap = w90_gdn_fp16snap_default();
        let w90_hc_64cu = w90_hc_64cu_default();
        let w90_dense_t16 = w90_dense_t16_default();
        let w90_in_proj = w90_in_proj_default();
        let w81_t32 = w81_t32_default();
        let w81_t17 = w81_t17_default();
        let use_w81_t64 = t >= 64 || (t >= 33 && w81_t32) || (t >= 17 && w81_t17);
        let w91_shexp_wmma = w91_shexp_wmma_default();
        let w91_gdn_ab_wmma = w91_gdn_ab_wmma_default();
        let w91_router_wmma = w91_router_wmma_default();
        let use_w91_shexp = batched && t <= 32 && w91_shexp_wmma && !use_w81_t64;
        let use_iqr_pre = t >= 256;
        let k_trellis_u5 = if t >= 64 {
            "ferrite_w81_trellis_u5_wmma_t64"
        } else if t > 16 {
            "ferrite_w66_trellis_u5_wmma_t32"
        } else {
            "ferrite_w66_trellis_u5_wmma"
        };
        let k_dense_i8_bf16 = if t >= 256 {
            if w88_dense_t128 {
                "ferrite_w88_dense_i8_proj_bf16_t128"
            } else {
                "ferrite_w83_dense_i8_proj_bf16_t128"
            }
        } else if use_w81_t64 {
            "ferrite_w81_dense_i8_proj_bf16_t64"
        } else if batched {
            "ferrite_dense_i8_proj_bf16_batched"
        } else {
            "ferrite_dense_i8_proj_bf16"
        };
        let k_dense_i8_bf16_512_wide = if use_w81_t64 {
            "ferrite_w81_dense_i8_proj_bf16_t64"
        } else if batched {
            "ferrite_dense_i8_proj_bf16_batched_scalar"
        } else {
            "ferrite_dense_i8_proj_bf16"
        };
        let k_dense_i8_f32 = if t >= 512 {
            if w88_dense_t128 {
                "ferrite_w88_dense_i8_proj_f32_t128"
            } else {
                "ferrite_w83_dense_i8_proj_f32_t128"
            }
        } else if use_w81_t64 {
            "ferrite_w81_dense_i8_proj_f32_t64"
        } else if use_w91_shexp {
            "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
        } else if batched {
            "ferrite_dense_i8_proj_f32_batched"
        } else {
            "ferrite_dense_i8_proj_f32"
        };
        // Wave 39C target 1 — the measured Wave 38C A/B crossover routing
        // (w38c_probe / w38c_dense_addendum, live R9700, best-of 3x20):
        //   * out_dim 512 (attn_k / attn_v, 20 launches/step): the scalar
        //     twin wins EVERY batched width (0.78 / 0.81 / 0.92x at
        //     T = 8 / 16 / 32) -> `_batched_scalar` always.
        //   * out_dim 2048 (ssm_out / attn_output / ple_value, 41
        //     launches/step): scalar wins T = 8 (0.81-1.04x), the WMMA
        //     twin wins T = 16 / 32 (1.25-2.02x) -> crossover at T = 8.
        //   * out_dim 8192 (ple_key, 1.45-4.28x WMMA) and the f32
        //     shexp_down (1.37-1.91x WMMA): keep the WMMA twins.
        let k_dense_i8_bf16_scalar = if batched {
            "ferrite_dense_i8_proj_bf16_batched_scalar"
        } else {
            "ferrite_dense_i8_proj_bf16"
        };
        let k_dense_i8_bf16_2048 = if batched && t <= 8 {
            k_dense_i8_bf16_scalar
        } else {
            k_dense_i8_bf16
        };
        let k_dense_i8_bf16_2048_out = if batched && t <= 32 && w90_dense_t16 && !use_w81_t64 {
            "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
        } else {
            k_dense_i8_bf16_2048
        };
        let k_dense_i8_bf16_512 = if batched && t <= 32 {
            k_dense_i8_bf16_scalar
        } else {
            k_dense_i8_bf16_512_wide
        };
        let push_qsa_kv = |steps: &mut Vec<KernelStep>, layer: usize| {
            if batched && t <= 32 && w90_dense_t16 && !use_w81_t64 {
                push_step(
                    steps,
                    "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16",
                    PlanPhase::ExactQsaKProj,
                    Some(layer),
                );
            } else {
                push_step(
                    steps,
                    k_dense_i8_bf16_512,
                    PlanPhase::ExactQsaKProj,
                    Some(layer),
                );
                push_step(
                    steps,
                    k_dense_i8_bf16_512,
                    PlanPhase::ExactQsaVProj,
                    Some(layer),
                );
            }
        };
        // Wave 43A target 3 (w43a_probe leg 3, live R9700, best of 3x20,
        // us/launch at T = 8/16/32): single 28.7/28.9/29.5 vs the EXACT
        // INT8 WMMA T_TILE = 16 batched twin 20.5/23.2/23.1 (1.40x/1.25x/
        // 1.28x) — the WMMA twin wins EVERY width, so every batched tape
        // (T >= 2) routes to it; T = 1 keeps the single-token kernel. The
        // scalar T_TILE = 4 twin (39.5/38.9/38.6) and the old 512-thread
        // T_TILE = 8 form (30.8/30.1/30.1) lose and stay probe-only /
        // retired. The WMMA fold carries the Wave 38C family tolerance
        // (exact int32 per 128-K group; the out_i8 codes stayed 0-diff).
        // Wave 57A D1: the fused gate+gate_up twin extends down to the
        // whole 2..8 window (w57a_probe leg S: B/A 0.839-0.951 across
        // T = 2..8, diffs 0/0/0 — the fused gate phase is the standalone
        // gate kernel's fold order verbatim). T > 8 keeps the Wave 52A
        // gate + batched pair (the sequential per-token gate dots lose at
        // T = 16/32: 1.118 / 1.407). T = 1 keeps the single kernel.
        let k_shexp_gate_up = if t >= 512 {
            "ferrite_w83_shexp_i8_gate_up_silu_had_t64"
        } else if use_w91_shexp {
            "ferrite_w91_shexp_gate_up_silu_wmma_t16"
        } else if batched && t <= 8 {
            "ferrite_shexp_i8_gate_up_silu_had_fused"
        } else if batched {
            "ferrite_shexp_i8_gate_up_silu_had_batched"
        } else {
            "ferrite_shexp_i8_gate_up_silu_had"
        };
        // Wave 39C: the lm_head width routing (w39c_probe leg 2, live
        // R9700, best of 3x20, real output.weight): the scalar sudot4
        // batched twin beats the WMMA kernel 2.0x at T = 4/8 (the WMMA
        // 16-token tile wastes half its columns below T = 16) and ties at
        // T = 16 (0.99x); the WMMA kernel wins T = 32 (1.16x — one 508 MiB
        // vocab pass per 16 tokens vs the scalar twin's four passes).
        // Wave 45A: the WMMA kernel re-bodies at ks-unroll 8 (the
        // w45a_probe leg L measured it 0.70x of the old body at
        // T = 8/16/32 with 0 diffs), the scalar twin still wins T = 8
        // (840 vs 1197 us) while the re-bodied kernel wins T = 16
        // (1212 vs 1739 us) and T = 32 (2136 vs 3362 us) — the
        // crossover moves from T <= 16 to T <= 8. Route scalar at
        // T <= 8, WMMA above.
        // Wave 75B: FERRITE_LM_HEAD_SCREENED=1 (default 0 until the live GPU
        // parity + benchmark run in integration) routes the batched
        // T = 2..8 LM head through the two-stage screened nibble-plane
        // pair (ferrite_lm_head_i8p_screen -> ferrite_lm_head_i8p_exact, the second
        // launch fired by the backend): stage 1 reads ONLY the 4+4 hi
        // nibble plane (254 MiB vs the 508 MiB i8 plane; Wave 76A replaces
        // the 6+2 bit-straddling top plane) and stage 2 scores the
        // survivors from the original plane with the scalar chain verbatim,
        // skipping dead chunks with the screen's per-(token, chunk) max
        // upper. T = 1 keeps the single-token kernel; T > 8 keeps the WMMA
        // routes (the pair's A/B is the integration gate).
        let lm_head_screened = batched && t <= 8 && lm_head_screened;
        let k_lm_head = if lm_head_screened {
            "ferrite_lm_head_i8p_screen"
        } else if batched {
            if t <= 8 {
                "ferrite_lm_head_i8_argmax_batched_scalar"
            } else if t > 16 {
                // Wave 55A D2: the dual-M-tile (T_TILE = 32) twin — the
                // 508 MB vocab plane read ONCE at T = 32 (grid.y = 1).
                "ferrite_lm_head_i8_argmax_batched_t32"
            } else {
                "ferrite_lm_head_i8_argmax_batched"
            }
        } else {
            "ferrite_lm_head_i8_argmax"
        };
        // Wave 32B: the two weight-heavy HC gate kernels route to their
        // batched weight-sharing companions at T >= 2 (T_TILE = 8; each
        // FP8 weight row read ONCE per tile). T = 1 keeps the single-token
        // kernels. The grouped RMSNorm half keeps its single kernel at any
        // T (grid (4, T) is not weight-bound).
        // A/B MEASUREMENT (live R9700, 2026-12-17): at T=16 the batched
        // companions measured 9.02 ms/step over the three HC rows vs the
        // singles' Wave 31A 4.733 ms — grid (33, 2) = 66 workgroups on 64
        // CUs is latency-bound (the Wave 30B shexp gate_up failure mode:
        // 0.92x-0.95x), while the singles' grid (33, T) reaches 528
        // workgroups and the L2 already absorbs the 16x weight re-reads.
        // Wave 40A target 2 measurement (w40a_probe leg 2, live R9700,
        // best of 3x20, us/launch): single 35.4/61.7/116.7, batched
        // 84.3/104.5/155.4, fused 159.7/329.2/592.9 at T = 8/16/32 —
        // the SINGLE pair wins every width, so HC routes single at
        // every T (the batched companions stay latency-bound; the Wave
        // 32B measurement holds at T = 32). The fused kernel (in-block
        // z recompute = 16x the down work) loses and stays registered
        // as the measured loser (manifest 99 -> 101, zero-spill gated).
        // Wave 43A target 1/2 measurement (w43a_probe legs 1/2, live
        // R9700, best of 3x20, us/launch at T = 8/16/32): down_inj
        // single 16.1/23.2/35.4 vs batched 61.4/68.7/123.4 vs the
        // high-parallelism hp2 (grid (132, ceil(T/8)), block 64)
        // 87.0/146.9/176.4 and hp4 (grid (66, ...), block 128)
        // 79.6/118.3/138.5 — the token-loop family is per-wave
        // LATENCY-bound (T_TILE x 16 serial steps per wave), so the
        // single keeps down_inj at every width. up_mix single
        // 21.2/43.2/81.0 vs the Wave 43A T_TILE = 4 / 256-thread
        // companion 35.5/40.9/64.2 — the companion wins T = 16 (1.06x)
        // and T = 32 (1.26x), so it routes at T > 16 (the c=4 verify
        // width) and the single keeps T <= 16.
        // Wave 51A GOLDMINE #1: the two weight-heavy HC gates re-route to
        // the batched BF16 WMMA twins at T >= 8 (the w51a_probe legs 1/2,
        // live R9700, best of 3x20). The singles launch grid.y = T and
        // re-read the 2 MiB E4M3 w_down / w_up ONCE PER TOKEN (the live
        // T=16 profile: hc_up_mix 3.534 ms + hc_down_inj 1.984 ms +
        // ffn_hc 2.373 ms = 41% of the step); the twins tile M = 16
        // tokens per launch at the native 16x16x16 BF16 WMMA rate, so
        // each weight matrix is read once per 16 tokens. The Wave 32B /
        // 40A / 43A scalar batched companions stay registered as the
        // measured losers (probe-only / T < 8 routes).
        let use_hc_pf2 = hc_pf2 && t >= 512;
        let use_moe_w84 = moe_w84 && t >= 256 && !use_pk_moe && moe_grouped;
        let use_hc_nonorm = use_hc_pf2 && use_moe_w84 && hc_nonorm;
        let k_hc_down_inj = if t >= 512 {
            "ferrite_w83_hc_down_inj_fp8_wmma_t64"
        } else if t >= 64 {
            "ferrite_w81_hc_down_inj_fp8_wmma_lds"
        } else if batched && t >= 8 {
            "ferrite_hc_down_inj_fp8_wmma"
        } else {
            "ferrite_hc_down_inj_fp8"
        };
        let k_hc_up_mix = if t >= 64 {
            "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"
        } else if batched && t >= 8 {
            "ferrite_hc_up_mix_quant_i8_wmma"
        } else if batched && t > 16 {
            "ferrite_hc_up_mix_quant_i8_batched"
        } else {
            "ferrite_hc_up_mix_quant_i8"
        };
        let k_hc_write_f32_slots = if use_hc_nonorm {
            if t >= 1536 && w88_moe_nt {
                "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"
            } else {
                "ferrite_w87_hc_write_bf16_slots_scale_1cta"
            }
        } else if use_moe_w84 {
            "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta"
        } else if (64..512).contains(&t) {
            "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"
        } else {
            "ferrite_hc_write_f32_and_grouped_rmsnorm_slots"
        };
        // Wave 56A leg H: at the measured T = 8 verify width the fused
        // hc_read_fused shape replaces the down_inj + up_mix PAIR with ONE
        // ticket-coupled launch (w56a_probe: B/A 0.804-0.809 across three
        // runs, x/i8/scales/inj diffs all 0).
        // Wave 57A D1: the fused read extends to T >= 16 ONLY — w57a_probe
        // leg H measured 0.791 (T=16) / 0.863 (T=32) against the WMMA
        // pair with 0 plane diffs (both halves verbatim), banking -80
        // launches/step at c=16 and the c=4 T=32 --dflash2 verify.
        // Wave 59A D1: the fused read ALSO replaces the SCALAR SINGLES at
        // T = 4..7 — w59a_probe leg H measured B/A 0.580-0.850 across two
        // runs (bar 0.90) with the f64 oracle parity preserved
        // (errB_z = 0, errB_inj <= 4.77e-7, errB_scales = 3.08e-5,
        // |errB - errA| <= 1.2e-7; the x plane drifts 1-2 bytes, the
        // bf16 ulp class). T = 2 KEEPS the singles (B/A 1.048 — the
        // 66-workgroup fused grid is latency-bound there); T = 3 is
        // unmeasured and keeps the singles. The trace's T=4..7 HC
        // tolerance aligns to the T=8 WMMA-fold band (see
        // ferrite_exact_layer_trace's cmp_f32_tol).
        // Wave 81: cap the global-spin-barrier fused HC read at `t <= 32`
        // (`grid.y <= 2` = <= 128 CTAs <= max resident on 64 CUs). Above T=32
        // (`T=64/128/256` wide prefill), `grid.y >= 4` (>= 256 CTAs) can
        // deadlock the inter-CTA spin barrier; T > 32 falls back cleanly to
        // the barrier-free 3-kernel BF16 WMMA HC path.
        // With `ferrite_w90_hc_write_*_norm_read_fused_64cu` collapsing write +
        // rmsnorm + down + up + FWHT + i8 quant into 1 launch, `T = 2..=3` also
        // uses fused HC (saving 160 launches/step and keeping WMMA parity uniform
        // across all verify widths `T = 2..=8`).
        let k_hc_fused = batched && t >= 2 && t <= 32;
        let k_hc_write_f32_fused = if w90_hc_64cu {
            "ferrite_w90_hc_write_f32_norm_read_fused_64cu"
        } else {
            "ferrite_w71_hc_write_f32_norm_read_fused"
        };
        let k_hc_write_bf16_fused = if w90_hc_64cu {
            "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"
        } else {
            "ferrite_w71_hc_write_bf16_norm_read_fused"
        };
        let push_hc = |steps: &mut Vec<KernelStep>, phase: PlanPhase, layer: Option<usize>| {
            if k_hc_fused {
                push_step(steps, "ferrite_w56_hc_read_fused", phase, layer);
            } else if use_hc_nonorm {
                if w88_hc_fold {
                    push_step(steps, "ferrite_w88_hc_pf2_prep_fp8_norm", phase, layer);
                    push_step(steps, "ferrite_w88_hc_down_inj_pf2_bal_folded", phase, layer);
                } else {
                    push_step(steps, "ferrite_w85_hc_pf2_prep_fp8", phase, layer);
                    push_step(steps, "ferrite_w87_hc_down_inj_pf2_bal_nonorm", phase, layer);
                }
                push_step(steps, "ferrite_w85_hc_down_reduce", phase, layer);
                push_step(steps, "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm", phase, layer);
            } else if use_hc_pf2 {
                push_step(steps, "ferrite_w85_hc_pf2_prep_fp8", phase, layer);
                push_step(steps, "ferrite_w85_hc_down_inj_pf2_bal", phase, layer);
                push_step(steps, "ferrite_w85_hc_down_reduce", phase, layer);
                push_step(steps, "ferrite_w85_hc_up_mix_pf4_quant_i8", phase, layer);
            } else {
                push_step(steps, k_hc_down_inj, phase, layer);
                push_step(steps, k_hc_up_mix, phase, layer);
            }
        };
        let mut steps: Vec<KernelStep> =
            Vec::with_capacity((layer_end - layer_start) * 24 + 8);
        for layer in layer_start..layer_end {
            // Wave 27A: the Layer-1 GPU PLE seam sits between layer
            // `ple_layer - 1`'s ExactHcWriteFfn and layer `ple_layer`'s
            // ExactHcRead. Emitting it at the TOP of the `ple_layer`
            // iteration keeps every range that covers layer `ple_layer`
            // (the backend's Stage 1 = [ple_layer, n_layers)) carrying the
            // 5 launches in stream order, and leaves the Stage-0 range
            // [0, ple_layer) untouched. The gather + `ple_e_bf16` H2D host
            // step precedes them (the runner queues it before this tape).
            if layer == cfg.ple_layer {
                push_step(
                    &mut steps,
                    "ple_gather_host",
                    PlanPhase::ExactPleGatherH2d,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    "ferrite_ple_fwht_quant_i8",
                    PlanPhase::ExactPleQuant,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    k_dense_i8_bf16,
                    PlanPhase::ExactPleKeyProj,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    k_dense_i8_bf16_2048,
                    PlanPhase::ExactPleValueProj,
                    Some(layer),
                );
                push_step(&mut steps, "ferrite_ple_gate_bf16", PlanPhase::ExactPleGate, Some(layer));
                push_step(
                    &mut steps,
                    "ferrite_ple_conv_inject_bf16",
                    PlanPhase::ExactPleConvInject,
                    Some(layer),
                );
            }
            // Wave 29A: layer `l >= 2`'s attn-block HC read rmsnorm is the
            // fused `(write(l-1) -> read(l))` step emitted HERE (the read
            // side owns it, so every range carrying layer `l` carries the
            // fusion in stream order). Layer 0/1 keep the standalone
            // rmsnorm: the Layer-1 GPU PLE seam runs between write(0) and
            // read(1), and the fused kernel would have to run after the
            // seam's in-place conv inject.
            let fused_read = layer >= cfg.ple_layer + 1;
            // HC read (attn/GDN/QSA block): the fused step (l >= 2) or 3
            // launches (l < 2), all do_fwht = 1. Wave 71A: at T=4..8 and
            // T >= 16 (`k_hc_fused`), `ferrite_w71_hc_write_f32_norm_read_fused`
            // fuses the slot-fold write+rmsnorm and the `w56_hc_read_fused`
            // read into ONE 3-phase launch (-38 launches/step).
            if fused_read {
                if k_hc_fused {
                    push_step(
                        &mut steps,
                        k_hc_write_f32_fused,
                        PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                        Some(layer),
                    );
                } else {
                    push_step(
                        &mut steps,
                        k_hc_write_f32_slots,
                        PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                        Some(layer),
                    );
                    push_hc(&mut steps, PlanPhase::ExactHcRead, Some(layer));
                }
            } else {
                push_step(
                    &mut steps,
                    if use_hc_nonorm {
                        "ferrite_w87_hc_grouped_rmsnorm_scale_only"
                    } else {
                        "ferrite_hc_grouped_rmsnorm_f32"
                    },
                    PlanPhase::ExactHcRead,
                    Some(layer),
                );
                push_hc(&mut steps, PlanPhase::ExactHcRead, Some(layer));
            }
            // Wave 32A: the DFlash2 tap of trunk layer `li` is layer
            // `li + 1`'s normed block input, left in `hc_x_bf16` by THIS
            // up-mix (verified DFlash2 tap contract). Taps [19, 23, 27, 31, 35] -> reads at layers
            // 20/24/28/32/36; the gather must run before the FFN read
            // overwrites `hc_x_bf16`.
            if dflash_taps && (20..=36).contains(&layer) && (layer - 20) % 4 == 0 {
                push_step(
                    &mut steps,
                    "ferrite_dflash2_tap_gather",
                    PlanPhase::DflashTapGather,
                    Some(layer),
                );
            }
            match cfg.layer_kind(layer) {
                LayerKind::Gdn => {
                    if w92_opts.gdn_in_proj_affine_i8 {
                        let k_in = if batched && t <= 32 && w90_in_proj && !use_w81_t64 {
                            "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
                        } else {
                            k_dense_i8_bf16
                        };
                        push_step(
                            &mut steps,
                            k_in,
                            PlanPhase::ExactGdnInProj,
                            Some(layer),
                        );
                    } else if use_iqr_pre {
                        push_step(
                            &mut steps,
                            "ferrite_w83_trellis_u5_decode_i8",
                            PlanPhase::ExactGdnInProj,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            if w88_dense_t128 {
                                "ferrite_w88_dense_i8_rowscale_bf16_t128"
                            } else {
                                "ferrite_w83_dense_i8_rowscale_bf16_t128"
                            },
                            PlanPhase::ExactGdnInProj,
                            Some(layer),
                        );
                    } else {
                        push_step(
                            &mut steps,
                            k_trellis_u5,
                            PlanPhase::ExactGdnInProj,
                            Some(layer),
                        );
                    }
                    push_step(
                        &mut steps,
                        if t >= 64 {
                            "ferrite_w83_dense_bf16_proj_wmma_t32"
                        } else if batched && t <= 32 && w91_gdn_ab_wmma {
                            "ferrite_w91_dense_bf16_proj_wmma_t16"
                        } else {
                            "ferrite_dense_bf16_proj"
                        },
                        PlanPhase::ExactGdnAbProj,
                        Some(layer),
                    );
                    // Per-token conv launches: the qkv row pitch (12288)
                    // and the conv input row (8192) disagree at T > 1.
                    // Wave 32A: the spec tape routes to the snapshot twin
                    // that also stores the post-token conv history.
                    // Wave 34A: the SPEC tape's conv is ONE launch per
                    // layer — the kernel takes t_count = t tokens with the
                    // qkv_width row pitch and stores the per-token
                    // snapshots itself (240 -> 30 launches per T=8 verify
                    // step). The plain chain tape keeps per-token launches.
                    // Wave 58A D3: the SPEC tape folds the conv+recurrent
                    // pair into ONE launch per GDN layer (w58a_probe leg
                    // F: 0.715-0.746 at T=3..8 across two runs, 0 diffs on
                    // hist/csnap/state/orow/ssn; T=2 neutral-to-win). The
                    // fused kernel carries the conv branch's inputs + the
                    // snap7 snapshot trio; the gdn_conv_out plane
                    // round-trip is gone (-30 launches per verify step).
                    // Wave 71B: the SPEC tape folds conv + recurrent + gated
                    // RMSNorm + FWHT-128 + quant_i8 into ONE launch per GDN
                    // layer (w71b_probe: 0/0/0/0/0/0 bit-exact vs the w58 +
                    // norm_gate_had pair, -30 launches/step, zero gdn_y_bf16
                    // DRAM round-trip).
                    if spec_anchor {
                        push_step(
                            &mut steps,
                            if w90_gdn_fp16snap {
                                "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
                            } else {
                                "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
                            },
                            PlanPhase::ExactGdnRecurrent,
                            Some(layer),
                        );
                    } else if t >= 64 {
                        // Wave 81 Phase 3: C=64 chunked WY BF16-WMMA GDN prefill
                        // (`prep -> kkt -> scan -> norm_gate_had`), replacing the
                        // O(T) serial VGPR recurrence at wide prefill chunks.
                        push_step(
                            &mut steps,
                            "ferrite_w81_gdn_wy_prep_c64",
                            PlanPhase::ExactGdnConv,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            "ferrite_w81_gdn_wy_kkt_c64",
                            PlanPhase::ExactGdnRecurrent,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            if w88_wy_v4 {
                                "ferrite_w88_gdn_wy_scan_c64_v4"
                            } else {
                                "ferrite_w81_gdn_wy_scan_c64"
                            },
                            PlanPhase::ExactGdnRecurrent,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            "ferrite_gdn_norm_gate_had_i8_batched",
                            PlanPhase::ExactGdnNormGate,
                            Some(layer),
                        );
                    } else if t > 16 {
                        // Wave 81: wide prefill (T > 16, e.g. T=32/128/256)
                        // runs ONE register-resident fused conv+recurrent+
                        // gated-RMSNorm+FWHT-128+quant_i8 launch per GDN layer,
                        // keeping the 2 MiB per-layer state in VGPRs across all
                        // T tokens (bit-exact vs the 3-stage path, eliminating
                        // T conv launches and (T-1) state DRAM reloads).
                        push_step(
                            &mut steps,
                            "ferrite_w81_gdn_prefill_fused",
                            PlanPhase::ExactGdnRecurrent,
                            Some(layer),
                        );
                    } else {
                        for _ in 0..t {
                            push_step(
                                &mut steps,
                                "ferrite_gdn_conv1d_silu_exact",
                                PlanPhase::ExactGdnConv,
                                Some(layer),
                            );
                        }
                        push_step(
                            &mut steps,
                            "ferrite_gdn_recurrent_exact",
                            PlanPhase::ExactGdnRecurrent,
                            Some(layer),
                        );
                        // Wave 30B: the gated-norm stage collapses into ONE
                        // strided batched launch at every T >= 2 (grid
                        // (n_v_heads, T, 1), bit-exact per row); T = 1 keeps
                        // the per-token single kernel.
                        if t == 1 {
                            push_step(
                                &mut steps,
                                "ferrite_gdn_norm_gate_had_i8",
                                PlanPhase::ExactGdnNormGate,
                                Some(layer),
                            );
                        } else {
                            push_step(
                                &mut steps,
                                "ferrite_gdn_norm_gate_had_i8_batched",
                                PlanPhase::ExactGdnNormGate,
                                Some(layer),
                            );
                        }
                    }
                    push_step(
                        &mut steps,
                        k_dense_i8_bf16_2048_out,
                        PlanPhase::ExactGdnOutProj,
                        Some(layer),
                    );
                }
                LayerKind::Qsa => {
                    if kv_only_last_layer
                        && layer == cfg.n_layers - 1
                        && !include_tail
                        && !spec_anchor
                    {
                        push_qsa_kv(&mut steps, layer);
                        push_step(
                            &mut steps,
                            "ferrite_qknorm_rope_kv_store_exact_i8",
                            PlanPhase::ExactQsaKvOnlyNormStore,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            "ferrite_qsa_index_bkey_update_bf16",
                            PlanPhase::ExactQsaIdxKeyOnly,
                            Some(layer),
                        );
                        continue;
                    }
                    if w92_opts.qsa_qg_proj_affine_i8 {
                        let k_qg = if batched && t <= 32 && w90_in_proj && !use_w81_t64 {
                            "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
                        } else {
                            k_dense_i8_bf16
                        };
                        push_step(
                            &mut steps,
                            k_qg,
                            PlanPhase::ExactQsaQgProj,
                            Some(layer),
                        );
                    } else if use_iqr_pre {
                        push_step(
                            &mut steps,
                            "ferrite_w83_trellis_u5_decode_i8",
                            PlanPhase::ExactQsaQgProj,
                            Some(layer),
                        );
                        push_step(
                            &mut steps,
                            if w88_dense_t128 {
                                "ferrite_w88_dense_i8_rowscale_bf16_t128"
                            } else {
                                "ferrite_w83_dense_i8_rowscale_bf16_t128"
                            },
                            PlanPhase::ExactQsaQgProj,
                            Some(layer),
                        );
                    } else {
                        push_step(
                            &mut steps,
                            k_trellis_u5,
                            PlanPhase::ExactQsaQgProj,
                            Some(layer),
                        );
                    }
                    push_qsa_kv(&mut steps, layer);
                    push_step(
                        &mut steps,
                        "ferrite_qknorm_rope_kv_store_exact_i8",
                        PlanPhase::ExactQsaQkNormRopeKv,
                        Some(layer),
                    );
                    push_step(
                        &mut steps,
                        "ferrite_attn_qsa_exact_i8",
                        PlanPhase::ExactQsaAttn,
                        Some(layer),
                    );
                    push_step(
                        &mut steps,
                        k_dense_i8_bf16_2048_out,
                        PlanPhase::ExactQsaOutProj,
                        Some(layer),
                    );
                }
            }
            // Wave 29A: the fused bf16 write + FFN-read RMSNorm replaces
            // the (ExactHcWriteResidual -> ExactHcReadFfn rmsnorm) pair.
            // Wave 71A: when `k_hc_fused` is active, collapse it with
            // `ferrite_w56_hc_read_fused` into `ferrite_w71_hc_write_bf16_norm_read_fused`
            // (-40 launches/step).
            if k_hc_fused {
                push_step(
                    &mut steps,
                    k_hc_write_bf16_fused,
                    PlanPhase::ExactHcWriteAndGroupedRmsnorm,
                    Some(layer),
                );
            } else {
                push_step(
                    &mut steps,
                    if use_hc_nonorm {
                        "ferrite_w87_hc_write_attn_scale_1cta"
                    } else {
                        "ferrite_hc_write_and_grouped_rmsnorm"
                    },
                    PlanPhase::ExactHcWriteAndGroupedRmsnorm,
                    Some(layer),
                );
                // FFN block: HC read residual (the rmsnorm half fused above)
                // + router + MoE + shared expert + the f32 residual write.
                push_hc(&mut steps, PlanPhase::ExactHcReadFfn, Some(layer));
            }
            // Wave 48A: at 2 <= T <= 16 the router AND the grouped-M16
            // builder fuse into ONE launch (`ferrite_router_topk8_fused_
            // buildgrp`, grid (T,1,1) block 1024, global arrive/depart
            // barrier). The w47a_probe leg F measured 0.83x at T=8 and
            // 0.87x at T=16 with 0 byte diffs on ids/weights + all five
            // descriptor planes; T=32 loses (1.66-1.79x — the 32-WG
            // barrier spin) and T=1 has no builder, so both keep the
            // two-kernel pair. The fused step keeps the ExactRouter
            // phase: the grid ([T,1,1]) and the per-layer counts are
            // unchanged; only the builder step disappears.
            let layer_gu_i8 = layer < 64 && ((w92_opts.moe_gate_up_i8_mask >> layer) & 1) != 0;
            let layer_dn_i8 = layer < 64 && ((w92_opts.moe_down_i8_mask >> layer) & 1) != 0;
            let layer_use_pk_moe = use_pk_moe && !layer_gu_i8 && !layer_dn_i8;
            if moe_grouped && (t <= 16 || (t <= 32 && batched && w91_router_wmma && !w90_router_split)) {
                if w90_router_split && t <= 16 {
                    push_step(
                        &mut steps,
                        "ferrite_w90_router_scores_e32_bf16",
                        PlanPhase::ExactRouter,
                        Some(layer),
                    );
                    push_step(
                        &mut steps,
                        "ferrite_w90_router_topk8_buildgrp_from_logits",
                        PlanPhase::ExactMoeBuildGroups,
                        Some(layer),
                    );
                } else {
                    push_step(
                        &mut steps,
                        if batched && w91_router_wmma {
                            "ferrite_w91_router_topk8_wmma_fused_buildgrp"
                        } else {
                            "ferrite_router_topk8_fused_buildgrp"
                        },
                        PlanPhase::ExactRouter,
                        Some(layer),
                    );
                }
            } else {
                push_step(
                    &mut steps,
                    if t >= 64 {
                        "ferrite_w83_router_topk8_wmma_t16"
                    } else {
                        "ferrite_router_topk8_fused"
                    },
                    PlanPhase::ExactRouter,
                    Some(layer),
                );
                if layer_use_pk_moe {
                    // Wave 75D / 92: persistent single-launch MoE tail (`gate_up` ->
                    // atomic group counter -> LDS `FWHT-128 + quant_i8` -> `down`
                    // -> ascending-k weighted combine into `moe_combined_f32`).
                    push_step(
                        &mut steps,
                        if use_w92_pk_lowt {
                            "ferrite_w92_pk_moe_u4_lowt"
                        } else {
                            "ferrite_pk_moe_u4_t8"
                        },
                        PlanPhase::ExactMoeGateUp,
                        Some(layer),
                    );
                } else if moe_grouped {
                    push_step(
                        &mut steps,
                        if use_moe_w84 {
                            if t >= 1024 {
                                "ferrite_w99_moe_build_groups_m128_atomic"
                            } else {
                                "ferrite_w82_moe_build_groups_m64_fast"
                            }
                        } else if t >= 512 {
                            "ferrite_w83_moe_build_groups_m128_fast"
                        } else if t >= 256 {
                            "ferrite_w82_moe_build_groups_m64_fast"
                        } else if t > 32 {
                            "ferrite_w81_moe_build_groups_m16_fast"
                        } else {
                            "ferrite_moe_build_groups_m16"
                        },
                        PlanPhase::ExactMoeBuildGroups,
                        Some(layer),
                    );
                }
            }
            if layer_use_pk_moe {
                // Wave 75D / 92: persistent single-launch MoE tail (`gate_up` ->
                // atomic group counter -> LDS `FWHT-128 + quant_i8` -> `down`
                // -> ascending-k weighted combine into `moe_combined_f32`).
                push_step(
                    &mut steps,
                    if use_w92_pk_lowt {
                        "ferrite_w92_pk_moe_u4_lowt"
                    } else {
                        "ferrite_pk_moe_u4_t8"
                    },
                    PlanPhase::ExactMoeGateUp,
                    Some(layer),
                );
            } else if use_moe_w84 {
                // Wave 85: M=64 (256..1024) uses w82 gu_m64 + w50 mid_fwht128 + w85 dn_m64_bf16;
                // M=128 (>=1024) uses w84 gu_m128_split_bf16 + w84 bf16_silu_fwht + w85 dn_m128_bf16.
                // Per-layer AffineI8Bf16 MoE layers route to `ferrite_moe_i8_*` twins.
                push_step(
                    &mut steps,
                    if layer_gu_i8 {
                        if t >= 1024 {
                            "ferrite_moe_i8_gate_up_grouped_m128"
                        } else {
                            "ferrite_moe_i8_gate_up_grouped_m64"
                        }
                    } else if t >= 1024 {
                        if w88_moe_gu {
                            "ferrite_w88_moe_dotrun_gu_m128_split_bf16"
                        } else {
                            "ferrite_w84_moe_dotrun_gu_m128_split_bf16"
                        }
                    } else {
                        "ferrite_w82_moe_dotrun_gu_m64"
                    },
                    PlanPhase::ExactMoeGateUp,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    if t >= 1024 && !layer_gu_i8 {
                        "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8"
                    } else {
                        "ferrite_moe_mid_fwht128_quant_i8"
                    },
                    PlanPhase::ExactMoeGateUpFwq,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    if layer_dn_i8 {
                        if t >= 1024 {
                            "ferrite_moe_i8_down_grouped_m128_bf16"
                        } else {
                            "ferrite_moe_i8_down_grouped_m64_bf16"
                        }
                    } else if t >= 1024 {
                        if t >= 1536 && use_hc_nonorm && w88_moe_dn_nt {
                            "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"
                        } else {
                            "ferrite_w85_moe_dotrun_dn_m128_bf16"
                        }
                    } else {
                        "ferrite_w85_moe_dotrun_dn_m64_bf16"
                    },
                    PlanPhase::ExactMoeDown,
                    Some(layer),
                );
            } else if moe_grouped {
                // Wave 65B / 81P2 / 82 / 83: T >= 512 uses M=128 (NT=8) double-buffered
                // w=A/x=B MoE pair; 256..512 uses M=64 (NT=4); 64..256 uses KW=1 M=16.
                // Per-layer AffineI8Bf16 MoE layers route to `ferrite_moe_i8_*` twins.
                push_step(
                    &mut steps,
                    if layer_gu_i8 {
                        if t >= 512 {
                            "ferrite_moe_i8_gate_up_grouped_m128"
                        } else if t >= 256 {
                            "ferrite_moe_i8_gate_up_grouped_m64"
                        } else {
                            "ferrite_moe_i8_gate_up_grouped_m16"
                        }
                    } else if t >= 512 {
                        "ferrite_w83_moe_dotrun_gu_m128"
                    } else if t >= 256 {
                        "ferrite_w82_moe_dotrun_gu_m64"
                    } else if t >= 64 {
                        "ferrite_w81_moe_dotrun_gu_kw1"
                    } else if w92_opts.use_w92_moe_prefetch {
                        "ferrite_w92_moe_dotrun_gate_up"
                    } else {
                        "ferrite_w65_moe_dotrun_gate_up"
                    },
                    PlanPhase::ExactMoeGateUp,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    "ferrite_moe_mid_fwht128_quant_i8",
                    PlanPhase::ExactMoeGateUpFwq,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    if layer_dn_i8 {
                        if t >= 512 {
                            "ferrite_moe_i8_down_grouped_m128_f32"
                        } else if t >= 256 {
                            "ferrite_moe_i8_down_grouped_m64_f32"
                        } else {
                            "ferrite_moe_i8_down_grouped_m16_f32"
                        }
                    } else if t >= 512 {
                        "ferrite_w83_moe_dotrun_dn_m128"
                    } else if t >= 256 {
                        "ferrite_w82_moe_dotrun_dn_m64"
                    } else if w92_opts.use_w92_moe_prefetch {
                        "ferrite_w92_moe_dotrun_down"
                    } else {
                        "ferrite_w65_moe_dotrun_down"
                    },
                    PlanPhase::ExactMoeDown,
                    Some(layer),
                );
            } else {
                push_step(
                    &mut steps,
                    "ferrite_moe_trellis_u4_gate_up_exact_i8",
                    PlanPhase::ExactMoeGateUp,
                    Some(layer),
                );
                push_step(
                    &mut steps,
                    "ferrite_moe_trellis_u4_down_exact_i8",
                    PlanPhase::ExactMoeDown,
                    Some(layer),
                );
            }
            if !(batched && t <= 8) && !use_w91_shexp {
                // Wave 57A D1: the fused gate_up carries the gate phase at
                // every 2 <= T <= 8 width (w57a_probe leg S); T > 8 keeps
                // the standalone gate launch (Wave 52A D3).
                // Wave 91B: `ferrite_w91_shexp_gate_up_silu_wmma_t16` also carries
                // the gate phase across 2 <= T <= 16 when enabled.
                push_step(
                    &mut steps,
                    "ferrite_shexp_gate_sigmoid_bf16",
                    PlanPhase::ExactShexpGate,
                    Some(layer),
                );
            }
            push_step(
                &mut steps,
                k_shexp_gate_up,
                PlanPhase::ExactShexpGateUp,
                Some(layer),
            );
            push_step(
                &mut steps,
                k_dense_i8_f32,
                PlanPhase::ExactShexpDown,
                Some(layer),
            );
            // Wave 29A: the f32 write fuses with the NEXT read's rmsnorm —
            // the fused step is emitted at the TOP of the next layer's
            // iteration (read-side ownership), so this write side emits
            // its standalone `ferrite_hc_write_residual_f32_tok` only when no
            // following read consumes it on this tape: layer 0 (the PLE
            // seam runs between it and read(1)), a range that ends at this
            // layer without a tail, or layer 39 when the tail does not own
            // the final fusion.
            let tail_fuses_last = include_tail
                && (layer_end >= cfg.n_layers || layer_start == layer_end);
            let next_read_in_range = layer + 1 < layer_end;
            // The seam layer's predecessor write (layer `ple_layer - 1`)
            // is NEVER fused: the seam's conv inject runs between it and
            // the next read, and the fused kernel would read pre-inject
            // residuals in the wrong order.
            let standalone_write = layer + 1 == cfg.ple_layer
                || (!next_read_in_range && !tail_fuses_last);
            if standalone_write {
                push_step(
                    &mut steps,
                    if use_moe_w84 {
                        "ferrite_w85_hc_write_residual_bf16_slots"
                    } else {
                        "ferrite_hc_write_residual_f32_tok_slots"
                    },
                    PlanPhase::ExactHcWriteFfn,
                    Some(layer),
                );
            }
        }
        if include_tail {
            // Wave 29A: the final collapse's rmsnorm fuses with the chain
            // last f32 write (`ferrite_hc_write_f32_and_grouped_rmsnorm`,
            // layer None -> `output_hc_norm`) when the tape reaches the
            // full chain OR the range is empty (the trace's tail leg: the
            // write part consumes the planes the caller left behind).
            // Otherwise the tail carries the standalone 3-launch collapse.
            let tail_fuses_last = layer_end >= cfg.n_layers || layer_start == layer_end;
            if tail_fuses_last {
                if k_hc_fused {
                    push_step(
                        &mut steps,
                        k_hc_write_f32_fused,
                        PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                        None,
                    );
                } else {
                    push_step(
                        &mut steps,
                        k_hc_write_f32_slots,
                        PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                        None,
                    );
                    push_hc(&mut steps, PlanPhase::ExactFinalNorm, None);
                }
            } else {
                push_step(
                    &mut steps,
                    if use_hc_nonorm {
                        "ferrite_w87_hc_grouped_rmsnorm_scale_only"
                    } else {
                        "ferrite_hc_grouped_rmsnorm_f32"
                    },
                    PlanPhase::ExactFinalNorm,
                    None,
                );
                push_hc(&mut steps, PlanPhase::ExactFinalNorm, None);
            }
            push_step(&mut steps, k_lm_head, PlanPhase::ExactLmHead, None);
        }
        let counts = compile_counts(cfg, steps.len());
        Self { steps, counts }
    }

    fn compile_inner(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        opts: DecodeGraphOptions,
        legacy_lm_head_names: bool,
    ) -> Self {
        let _ = batch_t; // batch width scales grid sizes, not the launch count
        let (lm, moe_gate_up, moe_down) = trunk_kernel_names(&opts, legacy_lm_head_names);
        let mut steps: Vec<KernelStep> = Vec::with_capacity(40 * 6 + 16);

        // --- PLE host-RAM prefetch: DFlash2 drafter hints -> n-gram rows hot.
        push_step(&mut steps, "ple_prefetch_host", PlanPhase::PlePrefetch, None);

        // --- 40 trunk layers. ---
        for layer in 0..cfg.n_layers {
            push_step(&mut steps, "ferrite_hc_read_rmsnorm_had_i8", PlanPhase::HcRead, Some(layer));
            match cfg.layer_kind(layer) {
                LayerKind::Gdn => {
                    push_step(&mut steps, "ferrite_gdn_recurrent_k128_v128", PlanPhase::GdnRecurrent, Some(layer));
                }
                LayerKind::Qsa => {
                    push_step(&mut steps, "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8", PlanPhase::QsaAttention, Some(layer));
                }
            }
            push_step(&mut steps, "ferrite_router_topk8_fused", PlanPhase::Router, Some(layer));
            push_step(&mut steps, moe_gate_up, PlanPhase::MoeGateUp, Some(layer));
            push_step(&mut steps, moe_down, PlanPhase::MoeDown, Some(layer));
            // Layer 1: the PLE Layer-2 injection vector H2D (<= 320 KB),
            // overlapped behind Layer 0 per ADR 0002.
            if layer == cfg.ple_layer {
                push_step(&mut steps, "ple_inject_h2d", PlanPhase::PleInjectH2d, Some(layer));
            }
        }

        // --- LM head. ---
        push_step(&mut steps, lm, PlanPhase::LmHead, None);

        // --- DFlash2 speculative block (5-layer drafter). ---
        if cfg.dflash2_layers > 0 {
            for _ in 0..cfg.dflash2_layers {
                push_step(&mut steps, "ferrite_dflash2_tap_gather", PlanPhase::DflashTapGather, None);
            }
            push_step(&mut steps, "dflash2_context_host", PlanPhase::DflashContext, None);
            push_step(&mut steps, "dflash2_query_host", PlanPhase::DflashQuery, None);
            push_step(&mut steps, "ferrite_dflash2_couple_verify", PlanPhase::DflashCoupleVerify, None);
        }

        // --- On-card step advance. ---
        push_step(&mut steps, "ferrite_step_advance_v1", PlanPhase::StepAdvance, None);

        let counts = compile_counts(cfg, steps.len());
        Self { steps, counts }
    }

    /// Wave 97 / v0.2 — rewrite this exact-trunk plan in place to dispatch the
    /// shared dynamic paged QSA (`ferrite_w97_*`) and batched spec PLE kernels.
    ///
    /// - `ExactPleConvInject`: routes to `ferrite_w97_ple_conv_inject_bf16_spec_batched`
    ///   when `spec_mode || active_c > 1` (`grid = (1, 32, active_c)`, `block = 256`),
    ///   and keeps `ferrite_ple_conv_inject_bf16` for non-spec `C = 1` prefill.
    /// - `ExactQsaIdxKeyOnly`: routes to `ferrite_w97_qsa_index_bkey_update_paged_bf16`
    ///   (`grid = (1, active_c, 1)`, `block = 128`).
    /// - `ExactQsaAttn`: maps every QSA attention / indexer kernel name through
    ///   [`paged_qsa_attn_kernel`] / [`paged_qsa_score_kernel`] / [`paged_qsa_bkey_kernel`].
    ///
    /// Note: `ExactGdnRecurrent` already emits a single
    /// `ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap` (or `w71` twin)
    /// launch per GDN layer with `grid.z = active_c` for `C = 1..=4` spec verify,
    /// and `ExactQsaQkNormRopeKv` (`ferrite_qknorm_rope_kv_store_exact_i8`) already
    /// writes directly to physical page IDs via `qsa_slot_to_page [T]`.
    pub fn rewrite_for_paged_qsa(
        &mut self,
        active_c: usize,
        tok_per_seq: usize,
        spec_mode: bool,
    ) {
        // Paged continuous-batching QSA KV supports i8 only; never rewrite
        // `ferrite_w97_*_paged` kernels to unpaged `ferrite_attn_qsa_exact_i4r`.
        rewrite_plan_for_paged_qsa(self, active_c, tok_per_seq, spec_mode);
    }

    /// Tier 3A completion — switch an unpaged exact-trunk plan to the `i4r`
    /// (rotated 4-bit) KV page layout end to end: the exact QK-norm/KV
    /// store emits i4r pages and the exact QSA attention reads them back.
    /// `KvDtype::I8` leaves the plan untouched (bit-identical default).
    /// Paged plans (`ferrite_w97_*_paged`) stay i8-only and are never rewritten.
    pub fn apply_kv_dtype(&mut self, dtype: ferrite_kv::KvDtype) {
        if dtype != ferrite_kv::KvDtype::I4R {
            return;
        }
        if self.steps.iter().any(|s| s.kernel.ends_with("_paged")) {
            return;
        }
        for s in &mut self.steps {
            s.kernel = match s.kernel {
                "ferrite_qknorm_rope_kv_store_exact_i8" => {
                    "ferrite_qknorm_rope_kv_store_exact_i4r"
                }
                "ferrite_attn_qsa_exact_i8"
                | "ferrite_w79c_attn_qsa_exact_i8_splitkv4" => "ferrite_attn_qsa_exact_i4r",
                other => other,
            };
        }
    }

    /// Wave 97 / v0.2 — build a speculative exact-trunk tape for `active_c`
    /// live sequences (`1..=4`) x `block_len` (`1..=8`) tokens per sequence
    /// using the shared paged QSA KV pool and batched spec PLE conv-inject.
    pub fn build_exact_trunk_spec_paged(
        cfg: &Qwen4ModelConfig,
        active_c: usize,
        block_len: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
    ) -> Self {
        let c = active_c.max(1);
        let b = block_len.max(1);
        let mut plan = Self::build_exact_trunk_spec(cfg, c * b, layer_start, layer_end, include_tail);
        plan.rewrite_for_paged_qsa(c, b, true);
        plan
    }

    /// Wave 97 / v0.2 — build a `C = 1` prefill tap-capture exact-trunk tape
    /// using the shared paged QSA KV pool (keeps `ferrite_ple_conv_inject_bf16`
    /// for non-spec `C = 1` prefill, rewrites QSA attention and kv-only bkey
    /// update to `ferrite_w97_*_paged`).
    pub fn build_exact_trunk_prefill_capture_paged(
        cfg: &Qwen4ModelConfig,
        batch_t: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        kv_only_last_layer: bool,
    ) -> Self {
        let t = batch_t.max(1);
        let mut plan = Self::build_exact_trunk_inner(
            cfg,
            t,
            layer_start,
            layer_end,
            include_tail,
            true,
            false,
            false,
            hc_pf2_default(),
            moe_w84_default(),
            kv_only_last_layer,
        );
        plan.rewrite_for_paged_qsa(1, t, false);
        plan
    }

    /// Wave 97 / v0.2 — full-option exact-trunk builder rewritten for shared
    /// paged QSA (`active_c = 1..=4`, `tok_per_seq = 1..=2048`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_exact_trunk_paged_with_options(
        cfg: &Qwen4ModelConfig,
        active_c: usize,
        tok_per_seq: usize,
        layer_start: usize,
        layer_end: usize,
        include_tail: bool,
        dflash_taps: bool,
        spec_anchor: bool,
        pk_moe: bool,
        hc_pf2: bool,
        moe_w84: bool,
        kv_only_last_layer: bool,
        hc_nonorm: bool,
        lm_head_screened: bool,
        w92_opts: ForwardPlanOptions,
    ) -> Self {
        let c = active_c.max(1);
        let tps = tok_per_seq.max(1);
        let mut plan = Self::build_exact_trunk_inner_with_w92(
            cfg,
            c * tps,
            layer_start,
            layer_end,
            include_tail,
            dflash_taps,
            spec_anchor,
            pk_moe,
            hc_pf2,
            moe_w84,
            kv_only_last_layer,
            hc_nonorm,
            lm_head_screened,
            w92_opts,
        );
        plan.rewrite_for_paged_qsa(c, tps, spec_anchor);
        plan
    }
}

/// Wave 97 / v0.2 — map any non-paged QSA attention kernel name to its shared
/// paged-KV (`ferrite_w97_*_paged`) equivalent.
#[inline]
pub const fn paged_qsa_attn_kernel(kernel: &'static str) -> &'static str {
    match kernel.as_bytes() {
        b"ferrite_attn_qsa_exact_i8" => "ferrite_w97_attn_qsa_exact_i8_paged",
        b"ferrite_w79c_attn_qsa_exact_i8_splitkv4" => "ferrite_w97_attn_qsa_splitkv4_i8_paged",
        b"ferrite_w83_attn_qsa_pair_splitkv_i8" => "ferrite_w97_attn_qsa_pair_splitkv_i8_paged",
        b"ferrite_w81_attn_qsa_exact_gqa8_wmma_i8" => {
            "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged"
        }
        b"ferrite_w88_attn_qsa_pair_i8_lds" | b"ferrite_w81_attn_qsa_pair_i8" => {
            "ferrite_w97_attn_qsa_pair_i8_lds_paged"
        }
        b"ferrite_w92_attn_usel_gqa8_i8" => "ferrite_w97_attn_usel_gqa8_i8_paged",
        b"ferrite_w92_attn_usel_fallback_pair_i8" => {
            "ferrite_w97_attn_usel_fallback_pair_i8_paged"
        }
        _ => kernel,
    }
}

/// Wave 97 / v0.2 — paged QSA block-indexer key update kernel name
/// (`grid = (1, active_c, 1)`, `block = 128`).
#[inline]
pub const fn paged_qsa_bkey_kernel() -> &'static str {
    "ferrite_w97_qsa_index_bkey_update_paged_bf16"
}

/// Wave 97 / v0.2 — map any non-paged QSA indexer page-scorer kernel name to
/// its shared paged-KV equivalent.
#[inline]
pub const fn paged_qsa_score_kernel(kernel: &'static str) -> &'static str {
    match kernel.as_bytes() {
        b"ferrite_qsa_score_pages_bf16_wmma" => "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
        b"ferrite_w92_qsa_score_pages_bf16_wmma_lds_q" => {
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
        }
        b"ferrite_w92_qsa_score_pages_bf16_wmma_m64" => {
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64"
        }
        _ => kernel,
    }
}

/// Wave 97 / v0.2 — preferred shared-paged QSA indexer page-scorer kernel.
/// Suite 19A silicon triage proved baseline `ferrite_qsa_score_pages_bf16_wmma`
/// beats `_lds_q` and `_m64` by ~1.5x on R9700, so the paged baseline WMMA
/// twin is preferred across both `C = 1` prefill and `C = 1..=4` decode/spec.
#[inline]
pub const fn paged_qsa_preferred_score_kernel(_active_c: usize, _tok_per_seq: usize) -> &'static str {
    "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
}

/// Wave 97 / v0.2 — select the PLE conv-inject kernel for shared-paged mode:
/// batched spec-aware kernel (`grid = (1, 32, active_c)`, `block = 256`) for
/// any spec verify or `active_c > 1` step, keeping `ferrite_ple_conv_inject_bf16`
/// for non-spec `C = 1` prefill.
#[inline]
pub const fn paged_ple_conv_inject_kernel(active_c: usize, spec_mode: bool) -> &'static str {
    if spec_mode || active_c > 1 {
        "ferrite_w97_ple_conv_inject_bf16_spec_batched"
    } else {
        "ferrite_ple_conv_inject_bf16"
    }
}

/// Wave 97 / v0.2 — rewrite an existing [`DecodeGraphPlan`] in place for shared
/// dynamic paged QSA KV (`C = 1..=4`, `tok_per_seq = 1..=2048`).
pub fn rewrite_plan_for_paged_qsa(
    plan: &mut DecodeGraphPlan,
    active_c: usize,
    tok_per_seq: usize,
    spec_mode: bool,
) {
    let c = active_c.max(1);
    let _ = tok_per_seq;
    for step in &mut plan.steps {
        match step.phase {
            PlanPhase::ExactPleConvInject => {
                step.kernel = paged_ple_conv_inject_kernel(c, spec_mode);
            }
            PlanPhase::ExactQsaIdxKeyOnly => {
                step.kernel = paged_qsa_bkey_kernel();
            }
            PlanPhase::ExactQsaAttn => {
                step.kernel = if step.kernel == "ferrite_qsa_index_bkey_update_bf16" {
                    paged_qsa_bkey_kernel()
                } else {
                    let scored = paged_qsa_score_kernel(step.kernel);
                    if scored != step.kernel {
                        scored
                    } else {
                        paged_qsa_attn_kernel(step.kernel)
                    }
                };
            }
            _ => {}
        }
    }
}

/// Wave 84: PF2/PF3 HC prefill pipeline default (`FERRITE_HC_PF2 != "0"`).
fn hc_pf2_default() -> bool {
    std::env::var("FERRITE_HC_PF2").map(|v| v != "0").unwrap_or(true)
}

/// Wave 84: Split-bf16 MoE + atomic-down + combined-buffer HC write default (`FERRITE_MOE_W84 != "0"`).
fn moe_w84_default() -> bool {
    std::env::var("FERRITE_MOE_W84").map(|v| v != "0").unwrap_or(true)
}

/// Wave 87: OutNorm elimination for wide-prefill HC (`FERRITE_HC_NONORM != "0"`, default `true`).
fn hc_nonorm_default() -> bool {
    std::env::var("FERRITE_HC_NONORM").map(|v| v != "0").unwrap_or(true)
}

/// Wave 75B / 89: two-stage screened nibble-plane LM head default (`FERRITE_LM_HEAD_SCREENED == "1"`).
pub(crate) fn lm_head_screened_default() -> bool {
    std::env::var("FERRITE_LM_HEAD_SCREENED")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Wave 88: Fold `norm_w` into `w_down`/`w_inj` during PF2 prep for `T >= 1536`
/// (Suite 15A: 1.25x at T=2048; `FERRITE_W88_HC_FOLD != "0"`, default `true`).
pub(crate) fn w88_hc_fold_default() -> bool {
    std::env::var("FERRITE_W88_HC_FOLD").map(|v| v != "0").unwrap_or(true)
}

/// Wave 88: M=128 split-bf16 MoE gate_up (`FERRITE_W88_MOE_GU=1` opt-in; Suite 15B: 0.98x at T=2048).
pub(crate) fn w88_moe_gu_default() -> bool {
    std::env::var("FERRITE_W88_MOE_GU").map(|v| v == "1").unwrap_or(false)
}

/// Wave 88: Non-temporal 1-CTA HC writer for `T >= 1536`
/// (Suite 15B: 1.46x at T=2048; `FERRITE_W88_MOE_NT != "0"`, default `true`).
pub(crate) fn w88_moe_nt_default() -> bool {
    std::env::var("FERRITE_W88_MOE_NT").map(|v| v != "0").unwrap_or(true)
}

/// Wave 88: Non-temporal MoE down (`FERRITE_W88_MOE_DN_NT=1` opt-in; Suite 15B: 0.91x vs cached `dn_m128_bf16`).
pub(crate) fn w88_moe_dn_nt_default() -> bool {
    std::env::var("FERRITE_W88_MOE_DN_NT").map(|v| v == "1").unwrap_or(false)
}

/// Wave 88: LDS-staged 64x128 dense i8 WMMA twins (`FERRITE_W88_DENSE_T128=1` opt-in;
/// default `false` — `w83` `kPBM=128` halves weight DRAM reads on `T=2048` prefill chunks).
pub(crate) fn w88_dense_t128_default() -> bool {
    std::env::var("FERRITE_W88_DENSE_T128").map(|v| v == "1").unwrap_or(false)
}

/// Route `ExactGdnInProj` and `ExactQsaQgProj` (`AffineI8Bf16`) at `T = 2..=16`
/// through `ferrite_w90_dense_i8_proj_bf16_wmma_t16` (`FERRITE_W90_IN_PROJ != "0"`, default `true`).
pub(crate) fn w90_in_proj_default() -> bool {
    std::env::var("FERRITE_W90_IN_PROJ").map(|v| v != "0").unwrap_or(true)
}

/// Route `T = 33..=63` dense i8 projections through `ferrite_w81_dense_i8_proj_*_t64`
/// (`FERRITE_W81_T32 != "0"`, default `true`).
pub(crate) fn w81_t32_default() -> bool {
    std::env::var("FERRITE_W81_T32").map(|v| v != "0").unwrap_or(true)
}

/// Opt-in `T = 17..=32` routing through `ferrite_w81_dense_i8_proj_*_t64`
/// (`FERRITE_W81_T17=1`, default `false`).
pub(crate) fn w81_t17_default() -> bool {
    std::env::var("FERRITE_W81_T17").map(|v| v == "1").unwrap_or(false)
}

/// Wave 88: LDS-staged Q-fragment QSA pair attention (`FERRITE_W88_QSA_LDS=1` opt-in; Suite 15D: 0.78-0.79x).
pub(crate) fn w88_qsa_lds_default() -> bool {
    std::env::var("FERRITE_W88_QSA_LDS").map(|v| v == "1").unwrap_or(false)
}

/// Wave 88: 4-CTA split-V C=64 GDN WY scan (`FERRITE_W88_WY_V4=1` opt-in; Suite 15E: 0.87-0.91x).
pub(crate) fn w88_wy_v4_default() -> bool {
    std::env::var("FERRITE_W88_WY_V4").map(|v| v == "1").unwrap_or(false)
}

/// Wave 90B: 64-CU split router (`ferrite_w90_router_scores_e32_bf16` +
/// `ferrite_w90_router_topk8_buildgrp_from_logits`) for `T <= 16` (`FERRITE_W90_ROUTER=1` opt-in, default `false`; Suite 17A: 0.96-0.98x, +73 us + 40 launches).
pub(crate) fn w90_router_split_default() -> bool {
    std::env::var("FERRITE_W90_ROUTER").map(|v| v == "1").unwrap_or(false)
}

/// Wave 90B: FP16-snapshot GDN spec kernel (`FERRITE_W90_GDN_FP16SNAP != "0"`, default `true`).
pub(crate) fn w90_gdn_fp16snap_default() -> bool {
    std::env::var("FERRITE_W90_GDN_FP16SNAP").map(|v| v != "0").unwrap_or(true)
}

/// Wave 90B: 64-CU 3-phase HC write+norm+read fused kernels (`FERRITE_W90_HC_64CU=1` opt-in, default `false`; Suite 17C: 0.63x, +630 us).
pub(crate) fn w90_hc_64cu_default() -> bool {
    std::env::var("FERRITE_W90_HC_64CU").map(|v| v == "1").unwrap_or(false)
}

/// Wave 90B: High-occupancy INT8 WMMA `T <= 16` dense & fused QSA K/V projections (`FERRITE_W90_DENSE_T16 != "0"`, default `true`).
pub(crate) fn w90_dense_t16_default() -> bool {
    std::env::var("FERRITE_W90_DENSE_T16").map(|v| v != "0").unwrap_or(true)
}

/// Wave 91B: High-occupancy INT8 WMMA SharedExp gate+up+SiLU and FWHT-128+down for `2 <= T <= 16` (`FERRITE_W91_SHEXP != "0"`, default `true`).
pub(crate) fn w91_shexp_wmma_default() -> bool {
    std::env::var("FERRITE_W91_SHEXP").map(|v| v != "0").unwrap_or(true)
}

/// Wave 91B: BF16 WMMA `gdn_ab_proj` for `2 <= T <= 16` (`FERRITE_W91_GDN_AB != "0"`, default `true`).
pub(crate) fn w91_gdn_ab_wmma_default() -> bool {
    std::env::var("FERRITE_W91_GDN_AB").map(|v| v != "0").unwrap_or(true)
}

/// Wave 91B: 32-CTA cooperative BF16 WMMA router+buildgrp for `2 <= T <= 16` (`FERRITE_W91_ROUTER != "0"`, default `true`).
pub(crate) fn w91_router_wmma_default() -> bool {
    std::env::var("FERRITE_W91_ROUTER").map(|v| v != "0").unwrap_or(true)
}

/// Wave 92: Low-T (`T <= 16`) persistent single-launch MoE tail (`ferrite_w92_pk_moe_u4_lowt`, `FERRITE_W92_PK_MOE_LOWT=1`, opt-in default `false`).
pub(crate) fn w92_pk_moe_lowt_default() -> bool {
    std::env::var("FERRITE_W92_PK_MOE_LOWT").map(|v| v == "1").unwrap_or(false)
}

/// Wave 92: Prefetch MoE dotrun gate_up/down (`ferrite_w92_moe_dotrun_{gate_up,down}`, `FERRITE_W92_MOE_PREFETCH=1`, opt-in default `false`).
pub(crate) fn w92_moe_prefetch_default() -> bool {
    std::env::var("FERRITE_W92_MOE_PREFETCH").map(|v| v == "1").unwrap_or(false)
}

/// Push one ordered step onto the tape.
fn push_step(
    steps: &mut Vec<KernelStep>,
    kernel: &'static str,
    phase: PlanPhase,
    layer: Option<usize>,
) {
    steps.push(KernelStep { ordinal: steps.len(), kernel, phase, layer, lora_slot: None });
}

/// Kernel-name selection shared by `compile_inner` and
/// `compile_full_trunk`: `(lm_head, moe_gate_up, moe_down)`.
///
/// LM head: the legacy entry point keeps its plan-level names
/// (`lm_head_i4` / `lm_head_bf16`, resolved by
/// `gfx1201_backend::manifest_kernel_name`); the option/full-trunk routes
/// name the manifest kernels directly.
///
/// MoE: the Wave 12 M=16 grouped-expert WMMA pair replaces the per-slot
/// Wave 6/7 WMMA pair one-for-one (each expert is decoded ONCE per
/// <= 16-token group instead of once per slot); the per-slot WMMA pair
/// replaces the scalar IQR kernels one-for-one (gate+up+SiLU fused into
/// the trellis WMMA kernel; the down-projection is bit-exact in FP8 E4M3).
fn trunk_kernel_names(
    opts: &DecodeGraphOptions,
    legacy_lm_head_names: bool,
) -> (&'static str, &'static str, &'static str) {
    let lm = if legacy_lm_head_names {
        if opts.use_w4_lm_head {
            "lm_head_i4"
        } else {
            "lm_head_bf16"
        }
    } else if opts.use_w4_lm_head {
        "ferrite_lm_head_w4_vocab"
    } else {
        "ferrite_lm_head_i8_argmax"
    };
    let moe_gate_up = if opts.use_grouped_m16_moe {
        "ferrite_wmma_moe_trellis_grouped_m16"
    } else if opts.use_wmma_moe {
        "ferrite_wmma_moe_trellis_u4_i8"
    } else {
        "ferrite_moe_iqr_gate_up_silu_had_i8"
    };
    let moe_down = if opts.use_grouped_m16_moe {
        "ferrite_wmma_moe_w4nl_down_grouped_m16"
    } else if opts.use_wmma_moe {
        "ferrite_wmma_moe_w4nl_down_i8"
    } else {
        "ferrite_moe_w4nl_down_i8"
    };
    (lm, moe_gate_up, moe_down)
}

fn compile_counts(cfg: &Qwen4ModelConfig, total: usize) -> DispatchCounts {
    let n_layers = cfg.n_layers;
    let n_qsa = cfg.layer_kinds().iter().filter(|k| **k == LayerKind::Qsa).count();
    let saved_from_hc_fusion = 2 * n_layers;
    let saved_from_fused_moe = 1 * n_layers;
    let saved_from_qsa = n_qsa;
    let saved = saved_from_hc_fusion + saved_from_fused_moe + saved_from_qsa;
    DispatchCounts {
        total_launches: total,
        unfused_launches: total + saved,
        saved_launches: saved,
        saved_from_fused_moe,
        saved_from_qsa,
        saved_from_hc_fusion,
    }
}

/// Serializes process-global routing env-gate mutations across unit tests
/// (two parallel test threads otherwise race `set_var` into a plan build).
/// Poison-tolerant so a failed assertion in one holder never cascades.
#[cfg(test)]
pub(crate) fn env_gate_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_covers_40_layers_with_gdn_qsa_kinds() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile(&cfg, 1, false);
        // Per layer: hc_read + attention + router + moe gate_up + moe down = 5,
        // plus 1 PLE inject H2D on layer 1.
        let per_layer = 5;
        let expected = 1 /* ple prefetch */
            + cfg.n_layers * per_layer
            + 1 /* ple inject */
            + 1 /* lm head */
            + cfg.dflash2_layers /* tap gathers */
            + 3 /* dflash context/query/verify */
            + 1 /* step advance */;
        assert_eq!(plan.steps.len(), expected, "step count for the 40-layer plan");

        // Every layer emits exactly one attention kernel of its kind.
        let gdn: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::GdnRecurrent).collect();
        let qsa: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::QsaAttention).collect();
        assert_eq!(gdn.len(), 30);
        assert_eq!(qsa.len(), 10);
        for s in &gdn {
            assert_eq!(s.kernel, "ferrite_gdn_recurrent_k128_v128");
        }
        for s in &qsa {
            assert_eq!(s.kernel, "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8");
        }
        // QSA layers are exactly 3, 7, ..., 39.
        let qsa_layers: Vec<usize> = qsa.iter().map(|s| s.layer.unwrap()).collect();
        assert_eq!(qsa_layers, (0..40).filter(|l| l % 4 == 3).collect::<Vec<_>>());
        // Orifices are ordered and unique.
        for (i, s) in plan.steps.iter().enumerate() {
            assert_eq!(s.ordinal, i);
        }
    }

    #[test]
    fn ple_prefetch_and_layer2_injection_placement() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile(&cfg, 1, false);
        // Prefetch is the very first step (before Layer 0's HC read).
        assert_eq!(plan.steps[0].phase, PlanPhase::PlePrefetch);
        assert_eq!(plan.steps[0].layer, None);
        // The PLE inject H2D sits on layer 1, after layer 1's MoE down and
        // before layer 2's HC read.
        let inject = plan.steps.iter().find(|s| s.phase == PlanPhase::PleInjectH2d).unwrap();
        assert_eq!(inject.layer, Some(1));
        let inject_pos = inject.ordinal;
        assert_eq!(plan.steps[inject_pos - 1].phase, PlanPhase::MoeDown);
        assert_eq!(plan.steps[inject_pos - 1].layer, Some(1));
        assert_eq!(plan.steps[inject_pos + 1].phase, PlanPhase::HcRead);
        assert_eq!(plan.steps[inject_pos + 1].layer, Some(2));
        // Exactly one inject step in the whole plan.
        assert_eq!(
            plan.steps.iter().filter(|s| s.phase == PlanPhase::PleInjectH2d).count(),
            1
        );
    }

    #[test]
    fn dispatch_counts_match_the_unfused_baseline_model() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile(&cfg, 1, false);
        let c = plan.counts;
        assert_eq!(c.saved_from_hc_fusion, 80, "2 launches x 40 layers");
        assert_eq!(c.saved_from_fused_moe, 40, "1 launch x 40 layers");
        assert_eq!(c.saved_from_qsa, 10, "1 launch x 10 QSA layers");
        assert_eq!(c.saved_launches, 130);
        assert_eq!(c.unfused_launches, c.total_launches + c.saved_launches);
        // 4bit LM head changes the kernel name, not the count.
        let plan4 = DecodeGraphPlan::compile(&cfg, 1, true);
        assert_eq!(plan4.counts.total_launches, plan.counts.total_launches);
        assert!(plan4.steps.iter().any(|s| s.kernel == "lm_head_i4"));
        assert!(plan.steps.iter().any(|s| s.kernel == "lm_head_bf16"));
    }

    #[test]
    fn dflash2_block_is_present_and_ordered() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile(&cfg, 1, false);
        let taps: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::DflashTapGather).collect();
        assert_eq!(taps.len(), 5, "5-layer DFlash2 drafter taps");
        // Order: taps -> context -> query -> couple_verify -> step_advance.
        let order: Vec<PlanPhase> = plan.steps[plan.steps.len() - 9..]
            .iter()
            .map(|s| s.phase)
            .collect();
        assert_eq!(
            order,
            vec![
                PlanPhase::DflashTapGather,
                PlanPhase::DflashTapGather,
                PlanPhase::DflashTapGather,
                PlanPhase::DflashTapGather,
                PlanPhase::DflashTapGather,
                PlanPhase::DflashContext,
                PlanPhase::DflashQuery,
                PlanPhase::DflashCoupleVerify,
                PlanPhase::StepAdvance,
            ]
        );
        // No-DFlash2 container: the block disappears.
        let mut cfg_no = cfg.clone();
        cfg_no.dflash2_layers = 0;
        let plan_no = DecodeGraphPlan::compile(&cfg_no, 1, false);
        assert!(!plan_no.steps.iter().any(|s| matches!(s.phase,
            PlanPhase::DflashTapGather | PlanPhase::DflashContext | PlanPhase::DflashQuery | PlanPhase::DflashCoupleVerify)));
        assert_eq!(plan_no.steps.last().unwrap().phase, PlanPhase::StepAdvance);
    }

    // -- Wave 8 Slice B: DecodeGraphOptions + compile_with_options --------

    #[test]
    fn r9700_fast_options_select_wmma_moe_and_w4_lm_head() {
        // The batched-throughput band (T >= 16) enables all three paths.
        let fast16 = DecodeGraphOptions::r9700_fast(16);
        assert!(fast16.use_wmma_moe);
        assert!(fast16.use_w4_lm_head);
        assert!(fast16.use_fp8_trunk_wmma, "T >= 16 enables the FP8 trunk WMMA path");
        // Below the band the trunk stays scalar.
        let fast1 = DecodeGraphOptions::r9700_fast(1);
        assert!(fast1.use_wmma_moe && fast1.use_w4_lm_head);
        assert!(!fast1.use_fp8_trunk_wmma, "T < 16 keeps the scalar trunk path");
        // Default keeps the scalar Wave-5 selection.
        let d = DecodeGraphOptions::default();
        assert!(!d.use_wmma_moe && !d.use_fp8_trunk_wmma && !d.use_w4_lm_head);
        assert!(!d.use_grouped_m16_moe, "the grouped M=16 pair is opt-in (Wave 13)");
    }

    #[test]
    fn compile_with_options_r9700_fast_emits_the_wmma_kernels() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_with_options(&cfg, DecodeGraphOptions::r9700_fast(16));
        // The option swap never changes the launch count: 212 steps, 130
        // saved vs the unfused baseline (342).
        assert_eq!(plan.counts.total_launches, 212);
        assert_eq!(plan.steps.len(), 212);
        assert_eq!(plan.counts.saved_launches, 130);
        assert_eq!(plan.counts.unfused_launches, 342);

        // Every MoE layer dispatches the WMMA pair, and nothing else does.
        let gate_up: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::MoeGateUp).collect();
        let down: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::MoeDown).collect();
        assert_eq!(gate_up.len(), 40);
        assert_eq!(down.len(), 40);
        for s in &gate_up {
            assert_eq!(s.kernel, "ferrite_wmma_moe_trellis_u4_i8", "layer {:?}", s.layer);
        }
        for s in &down {
            assert_eq!(s.kernel, "ferrite_wmma_moe_w4nl_down_i8", "layer {:?}", s.layer);
        }
        // The scalar MoE kernels are gone from the tape.
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_moe_iqr_gate_up_silu_had_i8"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_moe_w4nl_down_i8"));

        // The w4 LM head replaces the i8 GEMV + argmax head.
        let lm: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::LmHead).collect();
        assert_eq!(lm.len(), 1);
        assert_eq!(lm[0].kernel, "ferrite_lm_head_w4_vocab");

        // Orifices stay ordered and unique; the rest of the tape is untouched.
        for (i, s) in plan.steps.iter().enumerate() {
            assert_eq!(s.ordinal, i);
        }
        assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_hc_read_rmsnorm_had_i8"));
        assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_router_topk8_fused"));
    }

    #[test]
    fn compile_with_options_default_matches_compile_exactly() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Default options == the scalar selection. The plan kernel names
        // differ only where the legacy entry point keeps its plan-level
        // LM-head names (`lm_head_bf16` vs the manifest name); every other
        // step is identical.
        let scalar = DecodeGraphPlan::compile(&cfg, 1, false);
        let via_opts = DecodeGraphPlan::compile_with_options(&cfg, DecodeGraphOptions::default());
        assert_eq!(scalar.counts, via_opts.counts);
        let diff: Vec<_> = scalar
            .steps
            .iter()
            .zip(via_opts.steps.iter())
            .filter(|(a, b)| a.kernel != b.kernel)
            .collect();
        assert_eq!(diff.len(), 1, "only the LM-head name may differ");
        assert_eq!(diff[0].0.phase, PlanPhase::LmHead);
        assert_eq!(diff[0].0.kernel, "lm_head_bf16");
        assert_eq!(diff[0].1.kernel, "ferrite_lm_head_i8_argmax");

        // compile() itself is unchanged: legacy names + scalar MoE.
        assert!(scalar.steps.iter().any(|s| s.kernel == "ferrite_moe_iqr_gate_up_silu_had_i8"));
        assert!(scalar.steps.iter().any(|s| s.kernel == "ferrite_moe_w4nl_down_i8"));
        let legacy4 = DecodeGraphPlan::compile(&cfg, 1, true);
        assert!(legacy4.steps.iter().any(|s| s.kernel == "lm_head_i4"));
    }

    // -- Wave 13 Slice B: r9700_batched_m16 + the M=16 grouped pair --------

    #[test]
    fn r9700_batched_m16_selects_grouped_only_from_batch_4_up() {
        // T = 1 stays on the per-slot Wave 6/7 pair: one token's 8 routed
        // slots fill half an M=16 tile, so grouping cannot pay.
        let b1 = DecodeGraphOptions::r9700_batched_m16(1);
        assert!(!b1.use_grouped_m16_moe);
        assert!(b1.use_wmma_moe && b1.use_w4_lm_head);
        // The band boundary: T >= 4 turns the grouped pair on.
        for t in [4u32, 8, 16, 32, 64] {
            let b = DecodeGraphOptions::r9700_batched_m16(t);
            assert!(b.use_grouped_m16_moe, "T = {t} uses the M=16 grouped pair");
            assert!(b.use_wmma_moe && b.use_w4_lm_head);
            assert_eq!(b.use_fp8_trunk_wmma, t >= 16, "the FP8 trunk band is unchanged");
        }
        // r9700_fast is untouched: every backend r9700_fast(16) test keeps
        // asserting the per-slot pair.
        let f16 = DecodeGraphOptions::r9700_fast(16);
        assert!(!f16.use_grouped_m16_moe);
    }

    #[test]
    fn compile_with_options_batched_m16_emits_the_grouped_kernels() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_with_options(
            &cfg,
            DecodeGraphOptions::r9700_batched_m16(16),
        );
        // The grouped pair replaces the MoE kernels one-for-one: still the
        // exact 212-launch tape (208 GPU launches + 4 host/H2D steps).
        assert_eq!(plan.counts.total_launches, 212);
        assert_eq!(plan.steps.len(), 212);
        assert_eq!(plan.counts.saved_launches, 130);
        assert_eq!(plan.counts.unfused_launches, 342);

        // 40 grouped trellis gate_up + 40 grouped w4nl down = 80 MoE
        // dispatches, one pair per trunk layer.
        let gate_up: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::MoeGateUp).collect();
        let down: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::MoeDown).collect();
        assert_eq!(gate_up.len(), 40);
        assert_eq!(down.len(), 40);
        let grouped_gate_up = gate_up
            .iter()
            .filter(|s| s.kernel == "ferrite_wmma_moe_trellis_grouped_m16")
            .count();
        let grouped_down = down
            .iter()
            .filter(|s| s.kernel == "ferrite_wmma_moe_w4nl_down_grouped_m16")
            .count();
        assert_eq!(grouped_gate_up, 40, "all 40 layers emit the grouped trellis kernel");
        assert_eq!(grouped_down, 40, "all 40 layers emit the grouped w4nl down kernel");
        // The per-slot WMMA pair and the scalar kernels are gone.
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_u4_i8"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_w4nl_down_i8"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_moe_iqr_gate_up_silu_had_i8"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_moe_w4nl_down_i8"));

        // Everything else on the tape is untouched: the w4 LM head, the
        // HC/router/GDN/QSA kernels, and ordered unique orifices.
        let lm: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::LmHead).collect();
        assert_eq!(lm.len(), 1);
        assert_eq!(lm[0].kernel, "ferrite_lm_head_w4_vocab");
        assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_hc_read_rmsnorm_had_i8"));
        assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_router_topk8_fused"));
        for (i, s) in plan.steps.iter().enumerate() {
            assert_eq!(s.ordinal, i);
        }

        // T = 1 under the same constructor keeps the per-slot pair.
        let plan_t1 = DecodeGraphPlan::compile_with_options(
            &cfg,
            DecodeGraphOptions::r9700_batched_m16(1),
        );
        assert_eq!(plan_t1.counts.total_launches, 212);
        assert!(plan_t1.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_u4_i8"));
        assert!(!plan_t1.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_grouped_m16"));
    }

    // -- Wave 16 Slice A: compile_full_trunk -------------------------------

    #[test]
    fn compile_full_trunk_exact_step_count() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_full_trunk(&cfg, DecodeGraphOptions::default());
        // 1 PLE prefetch + 40 layers x 13 steps + 1 PLE inject (layer 1)
        // + FinalNorm + LmHead + 5 DFlash2 taps + context/query/verify
        // + StepAdvance = 1 + 520 + 1 + 2 + 8 + 1 = 533.
        let expected = 1 + cfg.n_layers * 13 + 1 + 2 + (cfg.dflash2_layers + 3) + 1;
        assert_eq!(expected, 533, "pinned geometry formula");
        assert_eq!(plan.steps.len(), expected);
        assert_eq!(plan.counts.total_launches, expected);
        // The unfused baseline model savings are per-layer, so they are
        // unchanged: 80 (HC fusion) + 40 (MoE) + 10 (QSA) = 130.
        assert_eq!(plan.counts.saved_launches, 130);
        assert_eq!(plan.counts.unfused_launches, expected + 130);
        // No-DFlash2 container: the block disappears, 525 steps.
        let mut cfg_no = cfg.clone();
        cfg_no.dflash2_layers = 0;
        let plan_no = DecodeGraphPlan::compile_full_trunk(&cfg_no, DecodeGraphOptions::default());
        assert_eq!(plan_no.steps.len(), 525);
        assert_eq!(plan_no.steps.last().unwrap().phase, PlanPhase::StepAdvance);
        // Orifices ordered and unique on both tapes.
        for p in [&plan, &plan_no] {
            for (i, s) in p.steps.iter().enumerate() {
                assert_eq!(s.ordinal, i);
            }
        }
    }

    #[test]
    fn compile_full_trunk_per_layer_phase_sequence() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_full_trunk(&cfg, DecodeGraphOptions::default());
        let layer_phases = |l: usize| -> Vec<PlanPhase> {
            plan.steps.iter().filter(|s| s.layer == Some(l)).map(|s| s.phase).collect()
        };
        // GDN layer 0: the full 13-step recurrent block.
        assert_eq!(
            layer_phases(0),
            vec![
                PlanPhase::HcRead,
                PlanPhase::GdnInProj,
                PlanPhase::GdnConv1d,
                PlanPhase::GdnRecurrent,
                PlanPhase::GdnOutProj,
                PlanPhase::HcWriteAttn,
                PlanPhase::HcReadFfn,
                PlanPhase::Router,
                PlanPhase::MoeGateUp,
                PlanPhase::MoeDown,
                PlanPhase::SharedExpGateUp,
                PlanPhase::SharedExpDown,
                PlanPhase::HcWriteFfn,
            ]
        );
        // QSA layer 3: the full 13-step sparse-attention block.
        assert_eq!(
            layer_phases(3),
            vec![
                PlanPhase::HcRead,
                PlanPhase::QsaQkvProj,
                PlanPhase::QsaQkNormRopeKv,
                PlanPhase::QsaAttention,
                PlanPhase::QsaOutProj,
                PlanPhase::HcWriteAttn,
                PlanPhase::HcReadFfn,
                PlanPhase::Router,
                PlanPhase::MoeGateUp,
                PlanPhase::MoeDown,
                PlanPhase::SharedExpGateUp,
                PlanPhase::SharedExpDown,
                PlanPhase::HcWriteFfn,
            ]
        );
        // Kernel names per phase kind: 30 GDN layers x 4 attention-block
        // steps, 10 QSA layers x 4, 40 layers x the shared FFN block.
        assert_eq!(
            plan.steps.iter().filter(|s| s.phase == PlanPhase::GdnInProj).count(),
            30
        );
        assert_eq!(
            plan.steps.iter().filter(|s| s.phase == PlanPhase::QsaQkvProj).count(),
            10
        );
        for s in plan.steps.iter().filter(|s| {
            matches!(
                s.phase,
                PlanPhase::GdnInProj | PlanPhase::GdnOutProj | PlanPhase::QsaQkvProj | PlanPhase::QsaOutProj
            )
        }) {
            assert_eq!(s.kernel, "ferrite_dense_i8_proj_bf16", "phase {:?}", s.phase);
        }
        assert!(plan.steps.iter().any(|s| s.phase == PlanPhase::GdnConv1d
            && s.kernel == "ferrite_gdn_conv1d_silu"));
        assert!(plan.steps.iter().any(|s| s.phase == PlanPhase::QsaQkNormRopeKv
            && s.kernel == "ferrite_qknorm_rope_kv_store_i8"));
        assert_eq!(
            plan.steps.iter().filter(|s| s.phase == PlanPhase::SharedExpGateUp).count(),
            40
        );
        assert!(plan.steps.iter().all(|s| s.phase != PlanPhase::SharedExpGateUp
            || s.kernel == "ferrite_shexp_i8_gate_up_silu_had"));
        assert!(plan.steps.iter().all(|s| s.phase != PlanPhase::SharedExpDown
            || s.kernel == "ferrite_dense_bf16_proj"));
        // HcWriteAttn uses ferrite_hc_write_residual (bf16); HcWriteFfn uses
        // ferrite_hc_write_residual_f32 (Wave 17: folds moe_accum_f32 + shexp_down_f32
        // directly on-GPU), 40 each.
        let attn_writes: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::HcWriteAttn).collect();
        assert_eq!(attn_writes.len(), 40, "HcWriteAttn count");
        assert!(attn_writes.iter().all(|s| s.kernel == "ferrite_hc_write_residual"));
        let ffn_writes: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::HcWriteFfn).collect();
        assert_eq!(ffn_writes.len(), 40, "HcWriteFfn count");
        assert!(ffn_writes.iter().all(|s| s.kernel == "ferrite_hc_write_residual_f32"));
        // HcReadFfn: 40 reads with the fused HC read kernel.
        assert_eq!(
            plan.steps.iter()
                .filter(|s| s.phase == PlanPhase::HcReadFfn && s.kernel == "ferrite_hc_read_rmsnorm_had_i8")
                .count(),
            40
        );
        // The PLE inject H2D sits on layer 1, after HcWriteFfn(1).
        let inject = plan.steps.iter().find(|s| s.phase == PlanPhase::PleInjectH2d).unwrap();
        assert_eq!(inject.layer, Some(1));
        assert_eq!(plan.steps[inject.ordinal - 1].phase, PlanPhase::HcWriteFfn);
        assert_eq!(plan.steps[inject.ordinal - 1].layer, Some(1));
    }

    #[test]
    fn compile_full_trunk_final_norm_immediately_before_lm_head() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_full_trunk(&cfg, DecodeGraphOptions::default());
        let norms: Vec<_> = plan.steps.iter().filter(|s| s.phase == PlanPhase::FinalNorm).collect();
        assert_eq!(norms.len(), 1, "exactly one FinalNorm");
        let f = norms[0];
        assert_eq!(f.kernel, "ferrite_hc_read_rmsnorm_had_i8");
        assert_eq!(f.layer, None, "FinalNorm is a global phase");
        assert_eq!(plan.steps[f.ordinal + 1].phase, PlanPhase::LmHead);
        // The step before FinalNorm is the last layer's HcWriteFfn.
        assert_eq!(plan.steps[f.ordinal - 1].phase, PlanPhase::HcWriteFfn);
        assert_eq!(plan.steps[f.ordinal - 1].layer, Some(39));
    }

    #[test]
    fn compile_full_trunk_grouped_m16_selection() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::compile_full_trunk(
            &cfg,
            DecodeGraphOptions::r9700_batched_m16(16),
        );
        assert_eq!(plan.steps.len(), 533);
        // All 40 MoE pairs are the M=16 grouped WMMA kernels; the w4 LM
        // head is selected; the lean 212 tape is untouched.
        assert_eq!(
            plan.steps.iter()
                .filter(|s| s.phase == PlanPhase::MoeGateUp
                    && s.kernel == "ferrite_wmma_moe_trellis_grouped_m16")
                .count(),
            40
        );
        assert_eq!(
            plan.steps.iter()
                .filter(|s| s.phase == PlanPhase::MoeDown
                    && s.kernel == "ferrite_wmma_moe_w4nl_down_grouped_m16")
                .count(),
            40
        );
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_u4_i8"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_moe_iqr_gate_up_silu_had_i8"));
        let lm = plan.steps.iter().find(|s| s.phase == PlanPhase::LmHead).unwrap();
        assert_eq!(lm.kernel, "ferrite_lm_head_w4_vocab");
        // T = 1 keeps the per-slot pair inside the full trunk too.
        let t1 = DecodeGraphPlan::compile_full_trunk(
            &cfg,
            DecodeGraphOptions::r9700_batched_m16(1),
        );
        assert!(t1.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_u4_i8"));
        assert!(!t1.steps.iter().any(|s| s.kernel == "ferrite_wmma_moe_trellis_grouped_m16"));
    }

    // -- Wave 24B: build_exact_trunk / build_exact_trunk_range ----------

    #[test]
    fn exact_trunk_step_counts_and_stage_split() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // T = 1: 6 PLE seam steps (1 host + 5 GPU) + 40 fused-HC layers +
        // 4 tail = 771 steps (770 GPU launches). Wave 29A: the fused
        // hc_write + grouped-rmsnorm pairs save 79 launches (40 bf16 +
        // 39 f32) vs the 850-step Wave 27A tape.
        // Wave 65B: T = 1 also routes the decoupled dot_run MoE chain
        // (`ferrite_router_topk8_fused_buildgrp` + `ferrite_w65_moe_dotrun_gate_up`
        // + `ferrite_moe_mid_fwht128_quant_i8` + `ferrite_w65_moe_dotrun_down`),
        // adding +40 `ExactMoeGateUpFwq` steps (731 -> 771 steps, 770 GPU).
        // Wave 90B: 64-CU split router is opt-in (`FERRITE_W90_ROUTER=1`, default `false`),
        // so T <= 16 keeps the fused router+buildgrp (771 steps, 770 GPU at T=1);
        // at 2 <= T <= 16 fused QSA K/V removes 10 `ExactQsaVProj` steps.
        let plan = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        assert_eq!(plan.steps.len(), 771);
        assert_eq!(plan.counts.total_launches, 771);
        let gpu = |p: &DecodeGraphPlan| {
            p.steps
                .iter()
                .filter(|s| s.phase != PlanPhase::ExactPleGatherH2d)
                .count()
        };
        assert_eq!(gpu(&plan), 770, "GPU launches at T=1");
        let stage0 = DecodeGraphPlan::build_exact_trunk_range(&cfg, 1, 0, 1, false);
        let stage1 = DecodeGraphPlan::build_exact_trunk_range(&cfg, 1, 1, cfg.n_layers, true);
        assert_eq!(stage0.steps.len(), 20);
        assert_eq!(stage1.steps.len(), 751);
        assert_eq!(gpu(&stage1), 750, "GPU launches in Stage 1");
        assert!(stage0.steps.iter().all(|s| s.phase != PlanPhase::ExactPleQuant));
        assert_eq!(stage0.steps.len() + stage1.steps.len(), plan.steps.len());
        // Orifices ordered and unique on every tape.
        for p in [&plan, &stage0, &stage1] {
            for (i, s) in p.steps.iter().enumerate() {
                assert_eq!(s.ordinal, i);
            }
        }
        let plan5 = DecodeGraphPlan::build_exact_trunk(&cfg, 5);
        assert_eq!(plan5.steps.len(), 731 + 30 * 4 - 81 - 79 - 10);
        // T = 0 clamps to the T = 1 tape.
        let plan0 = DecodeGraphPlan::build_exact_trunk(&cfg, 0);
        assert_eq!(plan0.steps.len(), 771);
    }

    #[test]
    fn exact_trunk_spec_tape_taps_and_spec_recurrent() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Wave 32A: the T = 8 spec tape = the T = 8 plain tape + the 5
        // DFlash2 tap gathers after the ExactHcRead up-mix of layers
        // 20/24/28/32/36, with every ExactGdnRecurrent routed to the
        // snapshot twin.
        //
        // Wave 33A: the MoE routing follows FERRITE_SPEC_UNGROUPED_MOE.
        // Default (unset): the spec verify keeps the zero-atomic
        // grouped-M16 pair, so the spec tape = plain tape + 5 taps.
        // Escape hatch `FERRITE_SPEC_UNGROUPED_MOE=1`: the Wave 32A
        // per-slot exact pair replaces the grouped quartet (one fewer
        // step per layer: no build-groups launch).
        let plain = DecodeGraphPlan::build_exact_trunk_range(&cfg, 8, 0, cfg.n_layers, true);
        unsafe { std::env::remove_var("FERRITE_SPEC_UNGROUPED_MOE") };
        // Wave 34A: the spec tape's conv is ONE collapsed launch per GDN
        // layer (t_count = 8 inside the kernel), so the spec tape carries
        // 7 fewer conv steps per GDN layer than the plain T=8 tape.
        let n_gdn_layers = cfg.n_layers - cfg.n_layers / 4;
        let conv_collapsed = 7 * n_gdn_layers;
        let spec = DecodeGraphPlan::build_exact_trunk_spec(&cfg, 8, 0, cfg.n_layers, true);
        // Wave 58A D3: the fold removes the standalone conv step per GDN
        // layer on top of the Wave 34A conv collapse.
        // Wave 71B: the fused conv+recurrent+norm+gate+had kernel also omits
        // the standalone ExactGdnNormGate step per GDN layer (-30 steps).
        assert_eq!(
            spec.steps.len(),
            plain.steps.len() + 5 - conv_collapsed - 2 * n_gdn_layers
        );
        assert_eq!(
            spec.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap")
                .count(),
            n_gdn_layers,
            "one fused conv+recurrent+norm_gate_had_fp16snap launch per GDN layer"
        );
        assert_eq!(
            spec.steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactGdnNormGate)
                .count(),
            0,
            "the standalone ExactGdnNormGate step is gone (fused into w71b/w90)"
        );
        assert_eq!(
            spec.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_gdn_conv1d_silu_exact_spec")
                .count(),
            0,
            "the standalone spec conv step is gone (folded)"
        );
        assert_eq!(
            plain.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_gdn_conv1d_silu_exact")
                .count(),
            8 * n_gdn_layers,
            "the plain tape keeps its per-token conv launches"
        );
        assert_eq!(
            spec.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp")
                .count(),
            cfg.n_layers
        );
        assert_eq!(
            spec.steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeBuildGroups)
                .count(),
            0
        );
        assert!(spec
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w65_moe_dotrun_down"));
        unsafe { std::env::set_var("FERRITE_SPEC_UNGROUPED_MOE", "1") };
        let spec_ug = DecodeGraphPlan::build_exact_trunk_spec(&cfg, 8, 0, cfg.n_layers, true);
        unsafe { std::env::remove_var("FERRITE_SPEC_UNGROUPED_MOE") };
        // Wave 65B: unit-tiled MoE codes in VRAM mean even FERRITE_SPEC_UNGROUPED_MOE=1
        // keeps the deterministic unit-tiled dot_run chain.
        assert_eq!(spec_ug.steps.len(), spec.steps.len());
        assert!(!spec_ug
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_moe_build_groups_m16"));
        assert!(spec_ug
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w65_moe_dotrun_gate_up"));
        let taps: Vec<_> = spec
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::DflashTapGather)
            .collect();
        assert_eq!(taps.len(), 5);
        assert_eq!(
            taps.iter().map(|s| s.layer.unwrap()).collect::<Vec<_>>(),
            vec![20, 24, 28, 32, 36]
        );
        // Each tap sits directly after its read layer's up-mix step (the
        // last writer of hc_x_bf16 before the FFN read overwrites it).
        for tap in &taps {
            let prev = &spec.steps[tap.ordinal - 1];
            // Wave 71A: layers 20..36's Attn/GDN HC read fuses with the
            // preceding FFN write+norm into `ferrite_w71_hc_write_f32_norm_read_fused`
            // (`FERRITE_W90_HC_64CU` is opt-in, default false).
            assert_eq!(prev.kernel, "ferrite_w71_hc_write_f32_norm_read_fused");
            assert_eq!(prev.phase, PlanPhase::ExactHcWriteF32AndGroupedRmsnorm);
            assert_eq!(prev.layer, tap.layer);
        }
        // The spec tape routes every GDN recurrent to the FUSED
        // conv+recurrent+norm_gate_had_fp16snap kernel (Wave 90B); the plain
        // tape never does (both MoE routings).
        for tape in [&spec, &spec_ug] {
            assert!(tape.steps.iter().all(|s| {
                s.phase != PlanPhase::ExactGdnRecurrent
                    || s.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
            }));
            assert!(tape
                .steps
                .iter()
                .any(|s| s.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"));
        }
        assert!(!plain
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_gdn_recurrent_exact_spec"));
        // Orifices stay ordered on both spec tapes.
        for tape in [&spec, &spec_ug] {
            for (i, s) in tape.steps.iter().enumerate() {
                assert_eq!(s.ordinal, i);
            }
        }
    }

    #[test]
    fn exact_trunk_prefill_capture_tape() {
        let _guard = env_gate_lock();
        // Wave 41C: the DFlash2 prefill tape keeps the 5 tap gathers
        // (drafter window ingest) but routes every GDN phase back to the
        // plain IN-PLACE kernels, so the prompt commits gdn_state_all /
        // gdn_conv_state_all without a restore_spec_state call.
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plain = DecodeGraphPlan::build_exact_trunk_range(&cfg, 5, 0, cfg.n_layers, true);
        let prefill =
            DecodeGraphPlan::build_exact_trunk_prefill_capture(&cfg, 5, 0, cfg.n_layers, true);
        // Same per-token conv / plain recurrent as the plain tape: the only
        // delta is the 5 tap gathers.
        assert_eq!(prefill.steps.len(), plain.steps.len() + 5);
        let taps: Vec<_> = prefill
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::DflashTapGather)
            .collect();
        assert_eq!(taps.len(), 5);
        assert_eq!(
            taps.iter().map(|s| s.layer.unwrap()).collect::<Vec<_>>(),
            vec![20, 24, 28, 32, 36]
        );
        let n_gdn_layers = cfg.n_layers - cfg.n_layers / 4;
        assert_eq!(
            prefill
                .steps
                .iter()
                .filter(|s| s.kernel == "ferrite_gdn_conv1d_silu_exact")
                .count(),
            5 * n_gdn_layers,
            "prefill tape keeps per-token conv launches"
        );
        assert!(
            prefill.steps.iter().all(|s| {
                s.phase != PlanPhase::ExactGdnRecurrent
                    || s.kernel == "ferrite_gdn_recurrent_exact"
            }),
            "prefill tape never routes the anchor-replay spec recurrent"
        );
        assert!(!prefill.steps.iter().any(|s| s.kernel.ends_with("_spec")));
    }

    #[test]
    fn exact_trunk_ple_seam_placement() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        // The 6 seam steps sit on layer 1 (cfg.ple_layer), directly after
        // layer 0's ExactHcWriteFfn and directly before layer 1's
        // ExactHcRead, in stream order: gather (host) -> quant -> key
        // proj -> value proj -> gate -> conv inject.
        let seam: Vec<&KernelStep> = plan
            .steps
            .iter()
            .filter(|s| {
                matches!(
                    s.phase,
                    PlanPhase::ExactPleGatherH2d
                        | PlanPhase::ExactPleQuant
                        | PlanPhase::ExactPleKeyProj
                        | PlanPhase::ExactPleValueProj
                        | PlanPhase::ExactPleGate
                        | PlanPhase::ExactPleConvInject
                )
            })
            .collect();
        assert_eq!(seam.len(), 6, "exactly one PLE seam on the tape");
        assert_eq!(
            seam.iter().map(|s| s.phase).collect::<Vec<_>>(),
            vec![
                PlanPhase::ExactPleGatherH2d,
                PlanPhase::ExactPleQuant,
                PlanPhase::ExactPleKeyProj,
                PlanPhase::ExactPleValueProj,
                PlanPhase::ExactPleGate,
                PlanPhase::ExactPleConvInject,
            ]
        );
        assert!(seam.iter().all(|s| s.layer == Some(cfg.ple_layer)));
        let first = seam[0].ordinal;
        assert_eq!(plan.steps[first - 1].phase, PlanPhase::ExactHcWriteFfn);
        assert_eq!(plan.steps[first - 1].layer, Some(0));
        assert_eq!(plan.steps[first + 6].phase, PlanPhase::ExactHcRead);
        assert_eq!(plan.steps[first + 6].layer, Some(1));
        // The two ferrite_dense_i8_proj_bf16 launches name the manifest kernel.
        assert_eq!(seam[2].kernel, "ferrite_dense_i8_proj_bf16");
        assert_eq!(seam[3].kernel, "ferrite_dense_i8_proj_bf16");
        assert_eq!(seam[1].kernel, "ferrite_ple_fwht_quant_i8");
        assert_eq!(seam[4].kernel, "ferrite_ple_gate_bf16");
        assert_eq!(seam[5].kernel, "ferrite_ple_conv_inject_bf16");
        // At T = 5 the seam is still exactly 6 steps (one gather + five
        // whole-chunk launches; the kernels walk T inside).
        let plan5 = DecodeGraphPlan::build_exact_trunk(&cfg, 5);
        let seam5: Vec<_> = plan5
            .steps
            .iter()
            .filter(|s| {
                matches!(
                    s.phase,
                    PlanPhase::ExactPleGatherH2d
                        | PlanPhase::ExactPleQuant
                        | PlanPhase::ExactPleKeyProj
                        | PlanPhase::ExactPleValueProj
                        | PlanPhase::ExactPleGate
                        | PlanPhase::ExactPleConvInject
                )
            })
            .collect();
        assert_eq!(seam5.len(), 6);
    }

    #[test]
    fn exact_trunk_per_layer_phase_sequence() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        let layer_phases = |l: usize| -> Vec<PlanPhase> {
            plan.steps.iter().filter(|s| s.layer == Some(l)).map(|s| s.phase).collect()
        };
        // GDN layer 0: standalone 3-launch HC read + 6 GDN + the fused
        // bf16 write/FFN-read + 2 FFN-read residuals + split router/buildgrp
        // + M=1 MoE + 3 shared-expert + the STANDALONE f32 write (the PLE seam
        // runs between write(0) and read(1), so layer 0's write never fuses).
        assert_eq!(
            layer_phases(0),
            vec![
                PlanPhase::ExactHcRead,
                PlanPhase::ExactHcRead,
                PlanPhase::ExactHcRead,
                PlanPhase::ExactGdnInProj,
                PlanPhase::ExactGdnAbProj,
                PlanPhase::ExactGdnConv,
                PlanPhase::ExactGdnRecurrent,
                PlanPhase::ExactGdnNormGate,
                PlanPhase::ExactGdnOutProj,
                PlanPhase::ExactHcWriteAndGroupedRmsnorm,
                PlanPhase::ExactHcReadFfn,
                PlanPhase::ExactHcReadFfn,
                PlanPhase::ExactRouter,
                PlanPhase::ExactMoeGateUp,
                PlanPhase::ExactMoeGateUpFwq,
                PlanPhase::ExactMoeDown,
                PlanPhase::ExactShexpGate,
                PlanPhase::ExactShexpGateUp,
                PlanPhase::ExactShexpDown,
                PlanPhase::ExactHcWriteFfn,
            ]
        );
        // Layer 1: the standalone read trio (the seam precedes it) + the
        // same fused shapes; its f32 write is consumed by layer 2's head
        // fusion (no ExactHcWriteFfn on this layer).
        let l1 = layer_phases(1);
        assert_eq!(l1.iter().filter(|p| **p == PlanPhase::ExactHcRead).count(), 3);
        assert!(l1.contains(&PlanPhase::ExactHcWriteAndGroupedRmsnorm));
        assert!(!l1.contains(&PlanPhase::ExactHcWriteFfn));
        // QSA layer 3: the head fusion (write(2) -> read(3) rmsnorm) +
        // 2 read residuals + the QSA block + the fused bf16 write +
        // 2 FFN-read residuals + split router/buildgrp + M=1 MoE + 3 shared-expert.
        assert_eq!(
            layer_phases(3),
            vec![
                PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                PlanPhase::ExactHcRead,
                PlanPhase::ExactHcRead,
                PlanPhase::ExactQsaQgProj,
                PlanPhase::ExactQsaKProj,
                PlanPhase::ExactQsaVProj,
                PlanPhase::ExactQsaQkNormRopeKv,
                PlanPhase::ExactQsaAttn,
                PlanPhase::ExactQsaOutProj,
                PlanPhase::ExactHcWriteAndGroupedRmsnorm,
                PlanPhase::ExactHcReadFfn,
                PlanPhase::ExactHcReadFfn,
                PlanPhase::ExactRouter,
                PlanPhase::ExactMoeGateUp,
                PlanPhase::ExactMoeGateUpFwq,
                PlanPhase::ExactMoeDown,
                PlanPhase::ExactShexpGate,
                PlanPhase::ExactShexpGateUp,
                PlanPhase::ExactShexpDown,
            ]
        );
        // Kind totals (T = 1): the three HC reads fire 3x on layers 0/1
        // and 2x on layers 2..39 (82 attn reads), 2x per layer for the FFN
        // residuals (80), the bf16 fusion 40x, the f32 fusion 39x (layer
        // 0's write is standalone; layer 39's fuses into the tail), and
        // every shared phase 40x (with fused router+buildgrp, 0 ExactMoeBuildGroups).
        for (phase, n) in [
            (PlanPhase::ExactHcRead, 82),
            (PlanPhase::ExactHcReadFfn, 80),
            (PlanPhase::ExactHcWriteResidual, 0),
            (PlanPhase::ExactHcWriteAndGroupedRmsnorm, 40),
            (PlanPhase::ExactHcWriteF32AndGroupedRmsnorm, 39),
            (PlanPhase::ExactHcWriteFfn, 1),
            (PlanPhase::ExactRouter, 40),
            (PlanPhase::ExactMoeBuildGroups, 0),
            (PlanPhase::ExactMoeGateUp, 40),
            (PlanPhase::ExactMoeGateUpFwq, 40),
            (PlanPhase::ExactMoeDown, 40),
            (PlanPhase::ExactShexpGate, 40),
            (PlanPhase::ExactShexpGateUp, 40),
            (PlanPhase::ExactShexpDown, 40),
            (PlanPhase::ExactFinalNorm, 2),
            (PlanPhase::ExactLmHead, 1),
        ] {
            assert_eq!(
                plan.steps.iter().filter(|s| s.phase == phase).count(),
                n,
                "{phase:?} count"
            );
        }
        // The fused f32 steps: 38 carry a layer (the head fusions of
        // layers 2..39) + 1 layer-None tail fusion.
        let f32_fused: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactHcWriteF32AndGroupedRmsnorm)
            .collect();
        assert_eq!(f32_fused.iter().filter(|s| s.layer.is_none()).count(), 1);
        // The tail is exactly the 4 global steps after layer 39's last
        // per-layer step (the fused final norm + 2 residuals + LM head).
        let tail: Vec<PlanPhase> = plan.steps[767..].iter().map(|s| s.phase).collect();
        assert_eq!(
            tail,
            vec![
                PlanPhase::ExactHcWriteF32AndGroupedRmsnorm,
                PlanPhase::ExactFinalNorm,
                PlanPhase::ExactFinalNorm,
                PlanPhase::ExactLmHead,
            ]
        );
        assert!(plan.steps[767..].iter().all(|s| s.layer.is_none()));
        // T = 5 (with default w90_router_split=false, w91_router_wmma=true) emits
        // fused `ferrite_w91_router_topk8_wmma_fused_buildgrp` per layer and 0
        // `ExactMoeBuildGroups`.
        let plan5 = DecodeGraphPlan::build_exact_trunk(&cfg, 5);
        assert_eq!(
            plan5
                .steps
                .iter()
                .filter(|s| s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp")
                .count(),
            40
        );
        assert_eq!(
            plan5
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeBuildGroups)
                .count(),
            0
        );
        // Wave 57A D1: the T = 5 tape carries the shexp + MoE fast routes
        // — the decoupled wg32 + fwht128-quant gate_up chain (w57a_probe
        // leg G: 0.757/0.950 at T = 2/5) and the fused shexp gate+gate_up
        // with NO standalone gate step (leg S: 0.839-0.929 at T = 2..7).
        // Wave 59A D1: the fused HC read ALSO routes at T = 4..7 over the
        // scalar singles (w59a_probe leg H: B/A 0.58-0.85, f64 oracle
        // parity preserved) — its count here is 81 (80 layer reads + the
        // tail read), not 0.
        let fast_routes = |p: &DecodeGraphPlan| -> (usize, usize, usize, usize, usize, usize) {
            (
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_w65_moe_dotrun_gate_up")
                    .count(),
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_moe_mid_fwht128_quant_i8")
                    .count(),
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16")
                    .count(),
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_w56_hc_read_fused")
                    .count(),
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused")
                    .count(),
                p.steps
                    .iter()
                    .filter(|s| s.kernel == "ferrite_w71_hc_write_f32_norm_read_fused")
                    .count(),
            )
        };
        assert_eq!(fast_routes(&plan5), (40, 40, 40, 2, 40, 39), "T=5 fast-route counts");
        assert!(!plan5.steps.iter().any(|s| s.phase == PlanPhase::ExactShexpGate));
        assert!(!plan5.steps.iter().any(|s| {
            s.phase == PlanPhase::ExactMoeGateUp
                && (s.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w"
                    || s.kernel == "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact")
        }));
        let plan6 = DecodeGraphPlan::build_exact_trunk(&cfg, 6);
        assert_eq!(plan6.steps.len(), 731 + 30 * 5 - 81 - 79 - 10);
        assert_eq!(fast_routes(&plan6), (40, 40, 40, 2, 40, 39), "T=6 fast-route counts");
        assert!(!plan6.steps.iter().any(|s| s.phase == PlanPhase::ExactShexpGate));
        assert!(plan5.steps.iter().all(|s| {
            s.phase != PlanPhase::ExactMoeDown
                || s.kernel == "ferrite_w65_moe_dotrun_down"
        }));
        // T = 1 also routes the unit-tiled dot_run MoE chain via the fused router+builder.
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactRouter
                    && s.kernel == "ferrite_router_topk8_fused_buildgrp")
                .count(),
            40
        );
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeBuildGroups)
                .count(),
            0
        );
        assert!(plan.steps.iter().all(|s| {
            s.phase != PlanPhase::ExactMoeGateUp
                || s.kernel == "ferrite_w65_moe_dotrun_gate_up"
        }));
        assert!(plan.steps.iter().all(|s| {
            s.phase != PlanPhase::ExactMoeDown
                || s.kernel == "ferrite_w65_moe_dotrun_down"
        }));
    }

    // -- Wave 30A: batched weight-sharing routing at T >= 2 -----------------

    /// The (phase, single-token kernel, batched companion, TT = 16 trellis
    /// twin) routing table: every dense-trunk + LM-head phase the Wave 30A
    /// companions replace. Wave 34A: the trellis rows carry their T > 8
    /// `_batched_t16` route in the 4th column; every other row repeats the
    /// T_TILE = 8 companion (no 16-wide twin exists for it).
    fn w30a_routing() -> [(PlanPhase, &'static str, &'static str, &'static str); 11] {
        [
            (PlanPhase::ExactGdnInProj, "ferrite_w66_trellis_u5_wmma", "ferrite_w66_trellis_u5_wmma", "ferrite_w66_trellis_u5_wmma"),
            (PlanPhase::ExactQsaQgProj, "ferrite_w66_trellis_u5_wmma", "ferrite_w66_trellis_u5_wmma", "ferrite_w66_trellis_u5_wmma"),
            (PlanPhase::ExactGdnOutProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched_scalar", "ferrite_dense_i8_proj_bf16_batched"),
            (PlanPhase::ExactQsaOutProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched_scalar", "ferrite_dense_i8_proj_bf16_batched"),
            (PlanPhase::ExactQsaKProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched_scalar", "ferrite_dense_i8_proj_bf16_batched_scalar"),
            (PlanPhase::ExactQsaVProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched_scalar", "ferrite_dense_i8_proj_bf16_batched_scalar"),
            (PlanPhase::ExactPleKeyProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched", "ferrite_dense_i8_proj_bf16_batched"),
            (PlanPhase::ExactPleValueProj, "ferrite_dense_i8_proj_bf16", "ferrite_dense_i8_proj_bf16_batched_scalar", "ferrite_dense_i8_proj_bf16_batched"),
            (PlanPhase::ExactShexpGateUp, "ferrite_shexp_i8_gate_up_silu_had", "ferrite_shexp_i8_gate_up_silu_had_batched", "ferrite_shexp_i8_gate_up_silu_had_batched"),
            (PlanPhase::ExactShexpDown, "ferrite_dense_i8_proj_f32", "ferrite_dense_i8_proj_f32_batched", "ferrite_dense_i8_proj_f32_batched"),
            (PlanPhase::ExactLmHead, "ferrite_lm_head_i8_argmax", "ferrite_lm_head_i8_argmax_batched_scalar", "ferrite_lm_head_i8_argmax_batched"),
        ]
    }

    #[test]
    fn w75b_screened_lm_head_env_gate() {
        // The env gate mutates a PROCESS-GLOBAL the routing table test
        // below also builds against; the mutex serializes the two so the
        // parallel test threads cannot interleave a set_var into a build.
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Default (env unset): the scalar batched twin stands at T = 2..8.
        unsafe { std::env::remove_var("FERRITE_LM_HEAD_SCREENED") };
        let plan = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(plan
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_lm_head_i8_argmax_batched_scalar"));
        assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_lm_head_i8p_screen"));
        // FERRITE_LM_HEAD_SCREENED=1: the batched T = 2..8 LM head routes to
        // the screen (the backend fires ferrite_lm_head_i8p_exact as its
        // second launch); T = 1 keeps the single kernel and T = 16 keeps
        // the WMMA route.
        unsafe { std::env::set_var("FERRITE_LM_HEAD_SCREENED", "1") };
        let plan8 = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(plan8.steps.iter().any(|s| s.kernel == "ferrite_lm_head_i8p_screen"));
        assert!(!plan8
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_lm_head_i8_argmax_batched_scalar"));
        let plan1 = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        assert!(!plan1.steps.iter().any(|s| s.kernel == "ferrite_lm_head_i8p_screen"));
        let plan16 = DecodeGraphPlan::build_exact_trunk(&cfg, 16);
        assert!(!plan16.steps.iter().any(|s| s.kernel == "ferrite_lm_head_i8p_screen"));
        unsafe { std::env::remove_var("FERRITE_LM_HEAD_SCREENED") };

        // Wave 89: explicit `lm_head_screened` parameter overrides env.
        let plan_dyn_on = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm_and_screened(
            &cfg, 8, 0, cfg.n_layers, true, false, false, false, false, false, false, false, true,
        );
        assert!(plan_dyn_on
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_lm_head_i8p_screen"));
        let plan_dyn_off = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm_and_screened(
            &cfg, 8, 0, cfg.n_layers, true, false, false, false, false, false, false, false, false,
        );
        assert!(plan_dyn_off
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_lm_head_i8_argmax_batched_scalar"));
    }

    #[test]
    fn exact_trunk_w30a_batched_kernel_routing() {
        // Serializes against w75b_screened_lm_head_env_gate (the env gate
        // flips FERRITE_LM_HEAD_SCREENED; these plans must build against a
        // stable value).
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // T = 1 keeps EVERY single-token kernel (the decode latency cannot
        // regress): no batched name appears anywhere on the tape.
        let plan1 = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        assert!(!plan1.steps.iter().any(|s| s.kernel.ends_with("_batched")));
        for (phase, single, _batched, _t16) in w30a_routing() {
            let steps: Vec<_> = plan1.steps.iter().filter(|s| s.phase == phase).collect();
            assert!(!steps.is_empty(), "{phase:?} absent from the T=1 tape");
            assert!(steps.iter().all(|s| s.kernel == single), "{phase:?} T=1");
        }
        // T >= 2 routes every one of them to the batched companion, and the
        // swapped phases keep their per-tape counts (the swap is 1:1; only
        // the per-token conv/norm-gate steps and the MoE builder change the
        // total step count). Wave 43A: ExactShexpGateUp now routes to its
        // EXACT INT8 WMMA batched twin at EVERY batched width (the
        // w43a_probe leg 3 A/B measured it 1.25x-1.40x over the single at
        // T = 8/16/32; the Wave 30B parallelism-bound exception is retired).
        for t in [2usize, 5, 8, 16, 32] {
            let plan = DecodeGraphPlan::build_exact_trunk(&cfg, t);
            for (phase, _single, batched, batched_t16) in w30a_routing() {
                let steps: Vec<_> = plan.steps.iter().filter(|s| s.phase == phase).collect();
                let n1 = plan1.steps.iter().filter(|s| s.phase == phase).count();
                if phase == PlanPhase::ExactQsaVProj && t <= 32 {
                    // Wave 90B+: QSA K+V fuse into one launch on ExactQsaKProj at 2 <= T <= 32.
                    assert!(steps.is_empty(), "ExactQsaVProj omitted at T={t}");
                    continue;
                }
                assert_eq!(steps.len(), n1, "{phase:?} count at T={t}");
                let expect = if phase == PlanPhase::ExactLmHead {
                    if t <= 8 {
                        "ferrite_lm_head_i8_argmax_batched_scalar"
                    } else if t > 16 {
                        "ferrite_lm_head_i8_argmax_batched_t32"
                    } else {
                        "ferrite_lm_head_i8_argmax_batched"
                    }
                } else if matches!(
                    phase,
                    PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj
                ) {
                    // Wave 67A: unit-tiled SWAR TrellisU5 WMMA (T > 16 -> _t32).
                    if t > 16 {
                        "ferrite_w66_trellis_u5_wmma_t32"
                    } else {
                        "ferrite_w66_trellis_u5_wmma"
                    }
                } else if matches!(
                    phase,
                    PlanPhase::ExactGdnOutProj | PlanPhase::ExactQsaOutProj
                ) && t <= 32
                {
                    // Wave 90B+: high-occupancy INT8 WMMA across 2 <= T <= 32.
                    "ferrite_w90_dense_i8_proj_bf16_wmma_t16"
                } else if phase == PlanPhase::ExactQsaKProj && t <= 32 {
                    // Wave 90B+: fused QSA K+V INT8 WMMA across 2 <= T <= 32.
                    "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16"
                } else if phase == PlanPhase::ExactShexpGateUp && t <= 32 {
                    // Wave 91B+: high-occupancy INT8 WMMA SharedExp gate+up+SiLU across 2 <= T <= 32.
                    "ferrite_w91_shexp_gate_up_silu_wmma_t16"
                } else if phase == PlanPhase::ExactShexpDown && t <= 32 {
                    // Wave 91B+: high-occupancy FWHT-128 + INT8 WMMA SharedExp down across 2 <= T <= 32.
                    "ferrite_w91_shexp_fwht_down_f32_wmma_t16"
                } else if t > 8 {
                    batched_t16
                } else {
                    batched
                };
                assert!(steps.iter().all(|s| s.kernel == expect), "{phase:?} T={t}");
            }
            // No single-token dense name survives on a batched tape
            // (Wave 43A: the shexp gate_up now routes to its WMMA batched
            // twin at every width; Wave 32B: the HC gate pair KEEPS its
            // single kernels at T <= 16 — the live R9700 A/B measured the
            // batched companions at 9.02 ms/step over the three T=16 HC
            // rows vs the singles' 4.97 ms: grid (33, 2) = 66 workgroups
            // on 64 CUs is latency-bound).
            for s in &plan.steps {
                assert!(
                    !matches!(
                        s.kernel,
                        "ferrite_dense_trellis_u5_proj_bf16"
                            | "ferrite_dense_i8_proj_bf16"
                            | "ferrite_dense_i8_proj_f32"
                            | "ferrite_lm_head_i8_argmax"
                    ),
                    "T={t} ord {} kept {kernel}",
                    s.ordinal,
                    kernel = s.kernel
                );
            }
            // Wave 51A: down_inj and up_mix route to their BF16 WMMA
            // twins at T >= 8 (the w51a_probe A/B). Wave 56A: T = 8
            // routes BOTH reads to the fused HC read. Wave 57A D1: T >= 16
            // joins the fused read (w57a_probe leg H: 0.791/0.863 vs the
            // WMMA pair, diffs 0). Wave 59A D1: T = 4..7 joins the fused
            // read over the SCALAR singles (w59a_probe leg H: B/A
            // 0.580-0.850, f64 oracle parity preserved); T = 2 KEEPS the
            // singles (B/A 1.048 — the fused grid is latency-bound there)
            // and T = 3 is unmeasured (keeps the singles).
            if (t >= 2 && t <= 8) || t >= 16 {
                assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_w56_hc_read_fused"));
                assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"));
                assert!(plan.steps.iter().any(|s| s.kernel == "ferrite_w71_hc_write_f32_norm_read_fused"));
                assert!(!plan.steps.iter().any(|s| {
                    matches!(
                        s.kernel,
                        "ferrite_hc_down_inj_fp8"
                            | "ferrite_hc_up_mix_quant_i8"
                            | "ferrite_hc_down_inj_fp8_wmma"
                            | "ferrite_hc_up_mix_quant_i8_wmma"
                            | "ferrite_hc_write_and_grouped_rmsnorm"
                            | "ferrite_hc_write_f32_and_grouped_rmsnorm_slots"
                    )
                }));
            } else {
                let exp_down = if t >= 9 { "ferrite_hc_down_inj_fp8_wmma" } else { "ferrite_hc_down_inj_fp8" };
                let exp_up = if t >= 9 { "ferrite_hc_up_mix_quant_i8_wmma" } else { "ferrite_hc_up_mix_quant_i8" };
                assert!(plan.steps.iter().any(|s| s.kernel == exp_down));
                assert!(plan.steps.iter().any(|s| s.kernel == exp_up));
                assert!(!plan.steps.iter().any(|s| s.kernel == "ferrite_w56_hc_read_fused"));
            }
        }
        // Wave 43A: at T = 17 the HC up_mix pair swaps to its T_TILE = 4
        // batched companion (the w43a_probe leg 2 A/B measured it 1.26x
        // over the single at T = 32, the c=4 verify width) and the shexp
        // gate_up carries its WMMA batched twin; down_inj keeps the
        // single (the w43a_probe leg 1 A/B: the single wins every width).
        // Wave 51A SUPERSEDES the HC legs: at T >= 8 both HC gates route
        // to the BF16 WMMA twins (the T_TILE = 4 companion and the
        // singles lose the measured A/B; they stay registered).
        // Wave 57A D1 SUPERSEDES both: T >= 16 routes the fused HC read
        // (w57a_probe leg H: 0.791 at T=16, 0.863 at T=32 against the
        // WMMA pair, diffs 0); T = 17 keeps the batched (non-fused)
        // shexp gate_up (T > 8).
        let plan17 = DecodeGraphPlan::build_exact_trunk(&cfg, 17);
        assert!(plan17.steps.iter().any(|s| s.kernel == "ferrite_w56_hc_read_fused"));
        assert!(plan17.steps.iter().any(|s| s.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"));
        assert!(plan17.steps.iter().any(|s| s.kernel == "ferrite_w71_hc_write_f32_norm_read_fused"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_down_inj_fp8_wmma"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_down_inj_fp8_batched"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_down_inj_fp8"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_up_mix_quant_i8_wmma"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_up_mix_quant_i8_batched"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_up_mix_quant_i8"));
        assert!(!plan17.steps.iter().any(|s| s.kernel == "ferrite_hc_down_up_fused_fp8_i8"));
        assert!(
            plan17
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactShexpGateUp)
                .all(|s| s.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16")
        );
        // The batched routing is phase-keyed only: a batched-decode range
        // plan (any layer window) carries the same companions. Wave 45A:
        // at T = 16 the lm_head carries the ks-unroll-8 WMMA kernel (the
        // scalar twin routes at T <= 8; the w45a_probe leg L A/B).
        let range = DecodeGraphPlan::build_exact_trunk_range(&cfg, 16, 3, 4, true);
        assert!(range.steps.iter().any(|s| s.kernel == "ferrite_lm_head_i8_argmax_batched"));
        assert!(range.steps.iter().all(|s| !s.kernel.contains("_batched") || s.kernel == "ferrite_lm_head_i8_argmax_batched" || s.kernel == "ferrite_lm_head_i8_argmax_batched_scalar" || s.kernel == "ferrite_hc_down_inj_fp8_batched" || s.kernel == "ferrite_hc_up_mix_quant_i8_batched" || matches!(s.phase, PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj | PlanPhase::ExactGdnOutProj | PlanPhase::ExactQsaOutProj | PlanPhase::ExactQsaKProj | PlanPhase::ExactQsaVProj | PlanPhase::ExactShexpGateUp | PlanPhase::ExactShexpDown | PlanPhase::ExactPleKeyProj | PlanPhase::ExactPleValueProj)));
    }

    #[test]
    fn exact_trunk_t5_carries_per_token_conv_and_norm_gate_steps() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let plan = DecodeGraphPlan::build_exact_trunk(&cfg, 5);
        // Every GDN layer: 5 conv steps + 1 recurrent + ONE batched
        // norm-gate step (Wave 30B collapses the T per-token norm-gate
        // launches into a single strided batched launch).
        let conv: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnConv && s.layer == Some(0))
            .collect();
        let norm: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnNormGate && s.layer == Some(0))
            .collect();
        assert_eq!(conv.len(), 5);
        assert_eq!(norm.len(), 1);
        assert_eq!(norm[0].kernel, "ferrite_gdn_norm_gate_had_i8_batched");
        // The recurrent step sits BETWEEN the conv run and the norm-gate
        // run (the conv rolls the history, the recurrent consumes it).
        let conv_ord = conv.iter().map(|s| s.ordinal).collect::<Vec<_>>();
        let rec = plan
            .steps
            .iter()
            .find(|s| s.phase == PlanPhase::ExactGdnRecurrent && s.layer == Some(0))
            .unwrap();
        let norm_ord = norm.iter().map(|s| s.ordinal).collect::<Vec<_>>();
        assert!(conv_ord.last().unwrap() < &rec.ordinal);
        assert!(rec.ordinal < *norm_ord.first().unwrap());
        // QSA layers carry no per-token steps.
        assert!(
            plan.steps
                .iter()
                .filter(|s| s.layer == Some(3)
                    && matches!(s.phase, PlanPhase::ExactGdnConv | PlanPhase::ExactGdnNormGate))
                .count()
                == 0
        );
    }

    #[test]
    fn w75d_pk_moe_replaces_three_moe_steps_up_to_t16() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        for t in [1usize, 5, 8, 16] {
            let base = DecodeGraphPlan::build_exact_trunk_range(&cfg, t, 0, cfg.n_layers, true);
            let pk = DecodeGraphPlan::build_exact_trunk_range_with_pk_moe(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                true,
            );
            assert_eq!(pk.steps.len() + 80, base.steps.len());
            let pk_steps: Vec<_> = pk
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeGateUp)
                .collect();
            assert_eq!(pk_steps.len(), cfg.n_layers);
            assert!(pk_steps.iter().all(|s| s.kernel == "ferrite_pk_moe_u4_t8"));
            assert_eq!(
                pk.steps
                    .iter()
                    .filter(|s| matches!(
                        s.phase,
                        PlanPhase::ExactMoeGateUpFwq | PlanPhase::ExactMoeDown
                    ))
                    .count(),
                0
            );
        }
        // T > 16 stays on the 3-step dotrun pipeline cleanly.
        for t in [17usize, 32] {
            let base = DecodeGraphPlan::build_exact_trunk_range(&cfg, t, 0, cfg.n_layers, true);
            let pk = DecodeGraphPlan::build_exact_trunk_range_with_pk_moe(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                true,
            );
            assert_eq!(pk.steps.len(), base.steps.len());
            assert!(pk.steps.iter().all(|s| s.kernel != "ferrite_pk_moe_u4_t8"));
        }
    }

    #[test]
    fn w84_wide_prefill_routing_and_fallbacks() {
        let _guard = env_gate_lock();
        for var in ["FERRITE_W88_DENSE_T128", "FERRITE_W81_T32", "FERRITE_W81_T17"] {
            unsafe { std::env::remove_var(var) };
        }
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // T=256 with Wave 85 ON: keeps faster w81 LDS+t32 HC (PF2 starts at T>=512) + M=64 w82/w85 BF16-slot MoE + BF16-slot HC writers.
        let p256 = DecodeGraphPlan::build_exact_trunk_range_with_options(
            &cfg,
            256,
            0,
            cfg.n_layers,
            true,
            false,
            true,
            true,
        );
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w81_hc_down_inj_fp8_wmma_lds"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"));
        assert!(!p256.steps.iter().any(|s| s.kernel.starts_with("ferrite_w85_hc_pf2")));
        assert!(!p256.steps.iter().any(|s| s.kernel.starts_with("ferrite_w84_hc_")));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w82_moe_build_groups_m64_fast"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w82_moe_dotrun_gu_m64"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_moe_mid_fwht128_quant_i8"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w85_moe_dotrun_dn_m64_bf16"));
        assert!(!p256.steps.iter().any(|s| s.kernel == "ferrite_w84_moe_dotrun_dn_m64_atomic"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_write_residual_bf16_slots"));
        // Wave 83 threshold fixes at T=256: t64 / batched beat t128 / shexp_t64.
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w81_dense_i8_proj_f32_t64"));
        assert!(!p256.steps.iter().any(|s| s.kernel == "ferrite_w88_dense_i8_proj_f32_t128"));
        assert!(!p256.steps.iter().any(|s| s.kernel == "ferrite_w83_dense_i8_proj_f32_t128"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_shexp_i8_gate_up_silu_had_batched"));
        assert!(!p256.steps.iter().any(|s| s.kernel == "ferrite_w83_shexp_i8_gate_up_silu_had_t64"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w81_gdn_wy_scan_c64"));
        assert!(p256.steps.iter().any(|s| s.kernel == "ferrite_w83_dense_i8_rowscale_bf16_t128"));
        // Restored graph_fork ordering: ExactMoeDown precedes ExactShexpGate/ExactShexpDown on every layer.
        for l in 0..cfg.n_layers {
            let moe_dn = p256.steps.iter().find(|s| s.layer == Some(l) && s.phase == PlanPhase::ExactMoeDown).unwrap();
            let shexp_g = p256.steps.iter().find(|s| s.layer == Some(l) && s.phase == PlanPhase::ExactShexpGate).unwrap();
            let shexp_dn = p256.steps.iter().find(|s| s.layer == Some(l) && s.phase == PlanPhase::ExactShexpDown).unwrap();
            assert!(moe_dn.ordinal < shexp_g.ordinal, "layer {l}: ExactMoeDown must precede ExactShexpGate");
            assert!(shexp_g.ordinal < shexp_dn.ordinal, "layer {l}: ExactShexpGate must precede ExactShexpDown");
        }

        // T=1024 with Wave 85/87/88 empirical defaults: keeps faster w87 HC nonorm (ks=4),
        // cached w85 dn_m128_bf16 + w87 scale_1cta (48 MiB <= 64 MiB MALL), w84 gu_m128, and w88 dense_t128.
        let p1024 = DecodeGraphPlan::build_exact_trunk_range_with_options(
            &cfg,
            1024,
            0,
            cfg.n_layers,
            true,
            false,
            true,
            true,
        );
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_pf2_prep_fp8"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w87_hc_down_inj_pf2_bal_nonorm"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_down_reduce"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w87_hc_write_bf16_slots_scale_1cta"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w87_hc_write_attn_scale_1cta"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w87_hc_grouped_rmsnorm_scale_only"));
        assert!(!p1024.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_down_inj_pf2_bal"));
        assert!(!p1024.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_up_mix_pf4_quant_i8"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w99_moe_build_groups_m128_atomic"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w84_moe_dotrun_gu_m128_split_bf16"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w85_moe_dotrun_dn_m128_bf16"));
        assert!(!p1024.steps.iter().any(|s| s.kernel == "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"));
        assert!(!p1024.steps.iter().any(|s| s.kernel == "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"));
        assert!(!p1024.steps.iter().any(|s| s.kernel == "ferrite_w84_moe_dotrun_dn_m128_atomic"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w83_dense_i8_proj_f32_t128"));
        assert!(p1024.steps.iter().any(|s| s.kernel == "ferrite_w83_shexp_i8_gate_up_silu_had_t64"));

        // T=1536 activates verified Suite 15 winners: w88 folded-norm HC (1.25x at T=2048) +
        // non-temporal 1-CTA HC writer (1.46x at T=2048) paired with cached w85 dn_m128_bf16.
        let p1536 = DecodeGraphPlan::build_exact_trunk_range_with_options(
            &cfg,
            1536,
            0,
            cfg.n_layers,
            true,
            false,
            true,
            true,
        );
        assert!(p1536.steps.iter().any(|s| s.kernel == "ferrite_w88_hc_pf2_prep_fp8_norm"));
        assert!(p1536.steps.iter().any(|s| s.kernel == "ferrite_w88_hc_down_inj_pf2_bal_folded"));
        assert!(p1536.steps.iter().any(|s| s.kernel == "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt"));
        assert!(p1536.steps.iter().any(|s| s.kernel == "ferrite_w85_moe_dotrun_dn_m128_bf16"));
        assert!(!p1536.steps.iter().any(|s| s.kernel == "ferrite_w88_moe_dotrun_dn_m128_bf16_nt"));

        // Wave 85 fallback when hc_nonorm=false (FERRITE_HC_NONORM=0): keeps Wave 85 HC kernels.
        let p1024_w85 = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm(
            &cfg, 1024, 0, cfg.n_layers, true, false, false, false, true, true, false, false,
        );
        assert!(p1024_w85.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_down_inj_pf2_bal"));
        assert!(p1024_w85.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_up_mix_pf4_quant_i8"));
        assert!(p1024_w85.steps.iter().any(|s| s.kernel == "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta"));
        assert!(!p1024_w85.steps.iter().any(|s| s.kernel.contains("_nonorm")));

        // Fallback (hc_pf2=false, moe_w84=false): NEVER routes ferrite_w83_hc_up_mix_quant_i8_wmma_t64.
        let p256_fb = DecodeGraphPlan::build_exact_trunk_range_with_options(
            &cfg,
            256,
            0,
            cfg.n_layers,
            true,
            false,
            false,
            false,
        );
        assert!(!p256_fb.steps.iter().any(|s| s.kernel == "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"));
        assert!(p256_fb.steps.iter().any(|s| s.kernel == "ferrite_w81_hc_up_mix_quant_i8_wmma_t32"));
        assert!(p256_fb.steps.iter().any(|s| s.kernel == "ferrite_w81_hc_down_inj_fp8_wmma_lds"));
        assert!(p256_fb.steps.iter().any(|s| s.kernel == "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta"));

        let p1024_fb = DecodeGraphPlan::build_exact_trunk_range_with_options(
            &cfg,
            1024,
            0,
            cfg.n_layers,
            true,
            false,
            false,
            false,
        );
        assert!(!p1024_fb.steps.iter().any(|s| s.kernel == "ferrite_w83_hc_up_mix_quant_i8_wmma_t64"));
        assert!(p1024_fb.steps.iter().any(|s| s.kernel == "ferrite_w83_hc_down_inj_fp8_wmma_t64"));
        assert!(p1024_fb.steps.iter().any(|s| s.kernel == "ferrite_hc_write_f32_and_grouped_rmsnorm_slots"));
    }

    #[test]
    fn w86_kv_only_last_layer_prunes_layer_39_and_preserves_dflash_taps() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let last = cfg.n_layers - 1;
        let full = DecodeGraphPlan::build_exact_trunk_range_with_kv_only(
            &cfg, 256, 0, cfg.n_layers, false, false,
        );
        let kv_only = DecodeGraphPlan::build_exact_trunk_range_with_kv_only(
            &cfg, 256, 0, cfg.n_layers, false, true,
        );

        // Layers 0..38 are identical between full and kv_only.
        let prefix_full: Vec<_> = full.steps.iter().filter(|s| s.layer != Some(last)).collect();
        let prefix_kv: Vec<_> = kv_only.steps.iter().filter(|s| s.layer != Some(last)).collect();
        assert_eq!(prefix_full.len(), prefix_kv.len());
        for (a, b) in prefix_full.iter().zip(prefix_kv.iter()) {
            assert_eq!((a.ordinal, a.phase, a.kernel, a.layer), (b.ordinal, b.phase, b.kernel, b.layer));
        }

        // Layer 39 keeps HC write/read (consuming Layer 38 FFN) + K/V proj +
        // KV-only store + indexer key update, and skips Q-proj, attention,
        // out-proj, MoE, and FFN.
        let l39: Vec<_> = kv_only.steps.iter().filter(|s| s.layer == Some(last)).collect();
        let l39_phases: Vec<_> = l39.iter().map(|s| s.phase).collect();
        assert!(l39_phases.contains(&PlanPhase::ExactHcWriteF32AndGroupedRmsnorm));
        assert!(l39_phases.contains(&PlanPhase::ExactHcRead));
        assert!(l39_phases.contains(&PlanPhase::ExactQsaKProj));
        assert!(l39_phases.contains(&PlanPhase::ExactQsaVProj));
        assert!(l39_phases.contains(&PlanPhase::ExactQsaKvOnlyNormStore));
        assert!(l39_phases.contains(&PlanPhase::ExactQsaIdxKeyOnly));
        for skipped in [
            PlanPhase::ExactQsaQgProj,
            PlanPhase::ExactQsaAttn,
            PlanPhase::ExactQsaOutProj,
            PlanPhase::ExactHcWriteAndGroupedRmsnorm,
            PlanPhase::ExactHcReadFfn,
            PlanPhase::ExactRouter,
            PlanPhase::ExactMoeBuildGroups,
            PlanPhase::ExactMoeGateUp,
            PlanPhase::ExactMoeGateUpFwq,
            PlanPhase::ExactMoeDown,
            PlanPhase::ExactShexpGate,
            PlanPhase::ExactShexpGateUp,
            PlanPhase::ExactShexpDown,
            PlanPhase::ExactHcWriteFfn,
        ] {
            assert!(!l39_phases.contains(&skipped), "Layer 39 must skip {skipped:?}");
        }

        // DFlash2 prefill-capture: Layer 35 tap (captured at Layer 36) and all
        // 5 tap gathers are completely untouched when kv_only_last_layer = true.
        let cap_full = DecodeGraphPlan::build_exact_trunk_inner(
            &cfg, 256, 0, cfg.n_layers, false, true, false, false, true, true, false,
        );
        let cap_kv = DecodeGraphPlan::build_exact_trunk_inner(
            &cfg, 256, 0, cfg.n_layers, false, true, false, false, true, true, true,
        );
        let taps_full: Vec<_> = cap_full
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::DflashTapGather)
            .map(|s| s.layer)
            .collect();
        let taps_kv: Vec<_> = cap_kv
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::DflashTapGather)
            .map(|s| s.layer)
            .collect();
        assert_eq!(taps_full, vec![Some(20), Some(24), Some(28), Some(32), Some(36)]);
        assert_eq!(taps_kv, taps_full);

        // When include_tail == true, Layer 39 is NOT pruned even if kv_only_last_layer == true.
        let with_tail = DecodeGraphPlan::build_exact_trunk_range_with_kv_only(
            &cfg, 256, 0, cfg.n_layers, true, true,
        );
        assert!(with_tail.steps.iter().any(|s| s.layer == Some(last) && s.phase == PlanPhase::ExactMoeDown));
        assert!(with_tail.steps.iter().any(|s| s.phase == PlanPhase::ExactLmHead));
    }

    #[test]
    fn w87_hc_nonorm_routing_and_partial_range() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Partial range with include_tail=true uses scale_only for ExactFinalNorm.
        let partial = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm(
            &cfg, 512, 2, 4, true, false, false, false, true, true, false, true,
        );
        let tail_rms: Vec<_> = partial
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactFinalNorm)
            .collect();
        assert_eq!(tail_rms[0].kernel, "ferrite_w87_hc_grouped_rmsnorm_scale_only");
        assert!(tail_rms.iter().any(|s| s.kernel == "ferrite_w85_hc_pf2_prep_fp8"));
        assert!(tail_rms.iter().any(|s| s.kernel == "ferrite_w87_hc_down_inj_pf2_bal_nonorm"));
        assert!(tail_rms.iter().any(|s| s.kernel == "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm"));

        // T=1536 partial range with include_tail=true uses Wave 88 folded-norm PF2.
        let partial_1536 = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm(
            &cfg, 1536, 2, 4, true, false, false, false, true, true, false, true,
        );
        let tail_1536: Vec<_> = partial_1536
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactFinalNorm)
            .collect();
        assert_eq!(tail_1536[0].kernel, "ferrite_w87_hc_grouped_rmsnorm_scale_only");
        assert!(tail_1536.iter().any(|s| s.kernel == "ferrite_w88_hc_pf2_prep_fp8_norm"));
        assert!(tail_1536.iter().any(|s| s.kernel == "ferrite_w88_hc_down_inj_pf2_bal_folded"));

        // T=256 does NOT enable use_hc_nonorm (requires use_hc_pf2 which needs T >= 512).
        let p256 = DecodeGraphPlan::build_exact_trunk_inner_with_nonorm(
            &cfg, 256, 0, cfg.n_layers, true, false, false, false, true, true, false, true,
        );
        assert!(!p256.steps.iter().any(|s| s.kernel.contains("w87_hc")));
    }

    #[test]
    fn w90_env_toggles_and_routing() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        for var in [
            "FERRITE_W90_ROUTER",
            "FERRITE_W90_GDN_FP16SNAP",
            "FERRITE_W90_HC_64CU",
            "FERRITE_W90_DENSE_T16",
            "FERRITE_W91_SHEXP",
            "FERRITE_W91_GDN_AB",
            "FERRITE_W91_ROUTER",
        ] {
            unsafe { std::env::remove_var(var) };
        }
        assert!(!w90_router_split_default());
        assert!(w90_gdn_fp16snap_default());
        assert!(!w90_hc_64cu_default());
        assert!(w90_dense_t16_default());

        // Default routing at T=8: w90_router=false, w90_hc_64cu=false, w90_dense_t16=true, w91_router=true.
        let p8_default = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp"));
        assert!(!p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_router_scores_e32_bf16"));
        assert!(!p8_default
            .steps
            .iter()
            .any(|s| s.phase == PlanPhase::ExactMoeBuildGroups));
        assert!(p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"));
        assert!(p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w71_hc_write_f32_norm_read_fused"));
        assert!(!p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"));
        assert!(!p8_default
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_hc_write_f32_norm_read_fused_64cu"));

        // 1. FERRITE_W90_ROUTER=1 opts T<=16 into the 64-CU split router.
        unsafe { std::env::set_var("FERRITE_W90_ROUTER", "1") };
        assert!(w90_router_split_default());
        let p8_router = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(p8_router
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_router_scores_e32_bf16"));
        assert!(p8_router
            .steps
            .iter()
            .any(|s| s.phase == PlanPhase::ExactMoeBuildGroups
                && s.kernel == "ferrite_w90_router_topk8_buildgrp_from_logits"));
        assert!(!p8_router
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_router_topk8_fused_buildgrp"
                || s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp"));
        unsafe { std::env::remove_var("FERRITE_W90_ROUTER") };

        // 2. FERRITE_W90_GDN_FP16SNAP=0 reverts spec GDN to w71 kernel.
        unsafe { std::env::set_var("FERRITE_W90_GDN_FP16SNAP", "0") };
        assert!(!w90_gdn_fp16snap_default());
        let spec_no_fp16 = DecodeGraphPlan::build_exact_trunk_spec(&cfg, 8, 0, cfg.n_layers, true);
        assert!(spec_no_fp16
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"));
        assert!(!spec_no_fp16
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"));
        unsafe { std::env::remove_var("FERRITE_W90_GDN_FP16SNAP") };

        // 3. FERRITE_W90_HC_64CU=1 opts into 64-CU 3-phase HC fused kernels.
        unsafe { std::env::set_var("FERRITE_W90_HC_64CU", "1") };
        assert!(w90_hc_64cu_default());
        let p8_hc64 = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(p8_hc64
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_hc_write_bf16_norm_read_fused_64cu"));
        assert!(p8_hc64
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_hc_write_f32_norm_read_fused_64cu"));
        assert!(!p8_hc64
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w71_hc_write_bf16_norm_read_fused"));
        assert!(!p8_hc64
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w71_hc_write_f32_norm_read_fused"));
        unsafe { std::env::remove_var("FERRITE_W90_HC_64CU") };

        // 4. FERRITE_W90_DENSE_T16=0 reverts OutProj & Qsa K/V at 2<=T<=16.
        unsafe { std::env::set_var("FERRITE_W90_DENSE_T16", "0") };
        assert!(!w90_dense_t16_default());
        let p8_no_dense = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(!p8_no_dense
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"));
        assert!(!p8_no_dense
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16"));
        assert_eq!(
            p8_no_dense
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactQsaVProj)
                .count(),
            cfg.n_layers / 4
        );
        assert!(p8_no_dense
            .steps
            .iter()
            .filter(|s| matches!(
                s.phase,
                PlanPhase::ExactGdnOutProj
                    | PlanPhase::ExactQsaOutProj
                    | PlanPhase::ExactQsaKProj
                    | PlanPhase::ExactQsaVProj
            ))
            .all(|s| s.kernel == "ferrite_dense_i8_proj_bf16_batched_scalar"));
        unsafe { std::env::remove_var("FERRITE_W90_DENSE_T16") };

        // Verify ExactPleValueProj stays on legacy k_dense_i8_bf16_2048 even when w90_dense_t16=true.
        let ple_v = p8_default
            .steps
            .iter()
            .find(|s| s.phase == PlanPhase::ExactPleValueProj)
            .unwrap();
        assert_eq!(ple_v.kernel, "ferrite_dense_i8_proj_bf16_batched_scalar");
    }

    #[test]
    fn w91_env_toggles_and_routing() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        for var in [
            "FERRITE_W90_ROUTER",
            "FERRITE_W91_SHEXP",
            "FERRITE_W91_GDN_AB",
            "FERRITE_W91_ROUTER",
        ] {
            unsafe { std::env::remove_var(var) };
        }
        assert!(w91_shexp_wmma_default());
        assert!(w91_gdn_ab_wmma_default());
        assert!(w91_router_wmma_default());

        // T = 1 stays on legacy single-token kernels even when all w91 toggles are true.
        let p1 = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        assert!(!p1.steps.iter().any(|s| s.kernel.starts_with("ferrite_w91_")));
        assert!(p1.steps.iter().any(|s| s.kernel == "ferrite_shexp_gate_sigmoid_bf16"));
        assert!(p1.steps.iter().any(|s| s.kernel == "ferrite_shexp_i8_gate_up_silu_had"));
        assert!(p1.steps.iter().any(|s| s.kernel == "ferrite_dense_i8_proj_f32"));
        assert!(p1.steps.iter().any(|s| s.kernel == "ferrite_dense_bf16_proj"));
        assert!(p1.steps.iter().any(|s| s.kernel == "ferrite_router_topk8_fused_buildgrp"));

        // Default batched routing at T = 8 and T = 16 routes all 3 w91 families.
        for t in [8usize, 16] {
            let p = DecodeGraphPlan::build_exact_trunk(&cfg, t);
            assert_eq!(
                p.steps.iter().filter(|s| s.phase == PlanPhase::ExactShexpGate).count(),
                0,
                "T={t}: ExactShexpGate omitted when w91 shexp WMMA is active"
            );
            assert_eq!(
                p.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactShexpGateUp
                        && s.kernel == "ferrite_w91_shexp_gate_up_silu_wmma_t16")
                    .count(),
                cfg.n_layers
            );
            assert_eq!(
                p.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactShexpDown
                        && s.kernel == "ferrite_w91_shexp_fwht_down_f32_wmma_t16")
                    .count(),
                cfg.n_layers
            );
            assert_eq!(
                p.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactGdnAbProj
                        && s.kernel == "ferrite_w91_dense_bf16_proj_wmma_t16")
                    .count(),
                cfg.n_layers - cfg.n_layers / 4
            );
            assert_eq!(
                p.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactRouter
                        && s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp")
                    .count(),
                cfg.n_layers
            );
            assert_eq!(
                p.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactMoeBuildGroups)
                    .count(),
                0
            );
        }

        // 1. FERRITE_W91_SHEXP=0 reverts SharedExp to w57/batched legacy kernels.
        unsafe { std::env::set_var("FERRITE_W91_SHEXP", "0") };
        assert!(!w91_shexp_wmma_default());
        let p8_no_shexp = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert_eq!(
            p8_no_shexp
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactShexpGate)
                .count(),
            0
        );
        assert!(p8_no_shexp
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactShexpGateUp)
            .all(|s| s.kernel == "ferrite_shexp_i8_gate_up_silu_had_fused"));
        assert!(p8_no_shexp
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactShexpDown)
            .all(|s| s.kernel == "ferrite_dense_i8_proj_f32_batched"));
        let p16_no_shexp = DecodeGraphPlan::build_exact_trunk(&cfg, 16);
        assert_eq!(
            p16_no_shexp
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactShexpGate)
                .count(),
            cfg.n_layers
        );
        assert!(p16_no_shexp
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactShexpGateUp)
            .all(|s| s.kernel == "ferrite_shexp_i8_gate_up_silu_had_batched"));
        assert!(p16_no_shexp
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactShexpDown)
            .all(|s| s.kernel == "ferrite_dense_i8_proj_f32_batched"));
        unsafe { std::env::remove_var("FERRITE_W91_SHEXP") };

        // 2. FERRITE_W91_GDN_AB=0 reverts ExactGdnAbProj at 2<=T<=16 to ferrite_dense_bf16_proj.
        unsafe { std::env::set_var("FERRITE_W91_GDN_AB", "0") };
        assert!(!w91_gdn_ab_wmma_default());
        for t in [8usize, 16] {
            let p_no_ab = DecodeGraphPlan::build_exact_trunk(&cfg, t);
            assert!(p_no_ab
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactGdnAbProj)
                .all(|s| s.kernel == "ferrite_dense_bf16_proj"));
        }
        unsafe { std::env::remove_var("FERRITE_W91_GDN_AB") };

        // 3. FERRITE_W91_ROUTER=0 reverts ExactRouter at 2<=T<=16 to ferrite_router_topk8_fused_buildgrp.
        unsafe { std::env::set_var("FERRITE_W91_ROUTER", "0") };
        assert!(!w91_router_wmma_default());
        for t in [8usize, 16] {
            let p_no_router = DecodeGraphPlan::build_exact_trunk(&cfg, t);
            assert!(p_no_router
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactRouter)
                .all(|s| s.kernel == "ferrite_router_topk8_fused_buildgrp"));
            assert!(!p_no_router
                .steps
                .iter()
                .any(|s| s.kernel == "ferrite_w91_router_topk8_wmma_fused_buildgrp"));
        }
        unsafe { std::env::remove_var("FERRITE_W91_ROUTER") };
    }

    #[test]
    fn w92_forward_plan_options_moe_routing() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        for var in ["FERRITE_W92_PK_MOE_LOWT", "FERRITE_W92_MOE_PREFETCH"] {
            unsafe { std::env::remove_var(var) };
        }

        let defaults = ForwardPlanOptions::default();
        assert!(!defaults.use_w92_pk_moe_lowt);
        assert!(!defaults.use_w92_moe_prefetch);
        assert!(!w92_pk_moe_lowt_default());
        assert!(!w92_moe_prefetch_default());

        // 1. Default options keep w65 dotrun kernels at T = 8.
        let p8_default = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 8, 0, cfg.n_layers, true, false, false, false, false, false, false, false, false,
            defaults,
        );
        assert_eq!(
            p8_default
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeGateUp && s.kernel == "ferrite_w65_moe_dotrun_gate_up")
                .count(),
            cfg.n_layers
        );
        assert_eq!(
            p8_default
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeDown && s.kernel == "ferrite_w65_moe_dotrun_down")
                .count(),
            cfg.n_layers
        );
        assert!(!p8_default.steps.iter().any(|s| s.kernel.starts_with("ferrite_w92_")));

        // 2. use_w92_pk_moe_lowt emits ferrite_w92_pk_moe_u4_lowt for T = 1..=16 and takes precedence over pk_moe.
        for (t, pk_moe) in [(1usize, false), (8, false), (8, true), (16, true)] {
            let p_lowt = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
                &cfg,
                t,
                0,
                cfg.n_layers,
                true,
                false,
                false,
                pk_moe,
                false,
                false,
                false,
                false,
                false,
                ForwardPlanOptions {
                    use_w92_pk_moe_lowt: true,
                    use_w92_moe_prefetch: true,
                    ..ForwardPlanOptions::default()
                },
            );
            assert_eq!(
                p_lowt
                    .steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactMoeGateUp && s.kernel == "ferrite_w92_pk_moe_u4_lowt")
                    .count(),
                cfg.n_layers,
                "T={t} pk_moe={pk_moe}: must emit ferrite_w92_pk_moe_u4_lowt across all layers"
            );
            assert!(!p_lowt.steps.iter().any(|s| s.kernel == "ferrite_pk_moe_u4_t8"));
            assert_eq!(
                p_lowt
                    .steps
                    .iter()
                    .filter(|s| matches!(s.phase, PlanPhase::ExactMoeGateUpFwq | PlanPhase::ExactMoeDown))
                    .count(),
                0
            );
        }

        // T > 16 stays off persistent MoE and routes T < 64 dotrun when use_w92_moe_prefetch is set.
        let p17_lowt = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg,
            17,
            0,
            cfg.n_layers,
            true,
            false,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            ForwardPlanOptions {
                use_w92_pk_moe_lowt: true,
                use_w92_moe_prefetch: true,
                ..ForwardPlanOptions::default()
            },
        );
        assert!(!p17_lowt.steps.iter().any(|s| s.kernel == "ferrite_w92_pk_moe_u4_lowt"));
        assert_eq!(
            p17_lowt
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeGateUp && s.kernel == "ferrite_w92_moe_dotrun_gate_up")
                .count(),
            cfg.n_layers
        );

        // 3. use_w92_moe_prefetch emits ferrite_w92_moe_dotrun_{gate_up,down} at T = 8.
        let p8_prefetch = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg,
            8,
            0,
            cfg.n_layers,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            ForwardPlanOptions {
                use_w92_pk_moe_lowt: false,
                use_w92_moe_prefetch: true,
                ..ForwardPlanOptions::default()
            },
        );
        assert_eq!(
            p8_prefetch
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeGateUp && s.kernel == "ferrite_w92_moe_dotrun_gate_up")
                .count(),
            cfg.n_layers
        );
        assert_eq!(
            p8_prefetch
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactMoeDown && s.kernel == "ferrite_w92_moe_dotrun_down")
                .count(),
            cfg.n_layers
        );
        assert!(!p8_prefetch.steps.iter().any(|s| s.kernel == "ferrite_w65_moe_dotrun_gate_up"));
        assert!(!p8_prefetch.steps.iter().any(|s| s.kernel == "ferrite_w65_moe_dotrun_down"));

        // 4. Env helpers wire through build_exact_trunk_inner_with_nonorm_and_screened.
        unsafe { std::env::set_var("FERRITE_W92_MOE_PREFETCH", "1") };
        let p8_env_pf = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(p8_env_pf.steps.iter().any(|s| s.kernel == "ferrite_w92_moe_dotrun_gate_up"));
        assert!(p8_env_pf.steps.iter().any(|s| s.kernel == "ferrite_w92_moe_dotrun_down"));
        unsafe { std::env::remove_var("FERRITE_W92_MOE_PREFETCH") };

        unsafe { std::env::set_var("FERRITE_W92_PK_MOE_LOWT", "1") };
        let p8_env_pk = DecodeGraphPlan::build_exact_trunk(&cfg, 8);
        assert!(p8_env_pk.steps.iter().any(|s| s.kernel == "ferrite_w92_pk_moe_u4_lowt"));
        unsafe { std::env::remove_var("FERRITE_W92_PK_MOE_LOWT") };
    }

    #[test]
    fn w97_paged_qsa_plans_cover_prefill_decode_and_c4_spec() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let n_qsa = (0..cfg.n_layers).filter(|l| l % 4 == 3).count();
        let n_gdn = cfg.n_layers - n_qsa;

        // 1. Direct kernel-name mapping helpers cover all Wave 97 QSA & PLE kernels.
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_attn_qsa_exact_i8"),
            "ferrite_w97_attn_qsa_exact_i8_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w79c_attn_qsa_exact_i8_splitkv4"),
            "ferrite_w97_attn_qsa_splitkv4_i8_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w83_attn_qsa_pair_splitkv_i8"),
            "ferrite_w97_attn_qsa_pair_splitkv_i8_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w81_attn_qsa_exact_gqa8_wmma_i8"),
            "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w88_attn_qsa_pair_i8_lds"),
            "ferrite_w97_attn_qsa_pair_i8_lds_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w81_attn_qsa_pair_i8"),
            "ferrite_w97_attn_qsa_pair_i8_lds_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w92_attn_usel_gqa8_i8"),
            "ferrite_w97_attn_usel_gqa8_i8_paged"
        );
        assert_eq!(
            paged_qsa_attn_kernel("ferrite_w92_attn_usel_fallback_pair_i8"),
            "ferrite_w97_attn_usel_fallback_pair_i8_paged"
        );
        assert_eq!(
            paged_qsa_bkey_kernel(),
            "ferrite_w97_qsa_index_bkey_update_paged_bf16"
        );
        assert_eq!(
            paged_qsa_score_kernel("ferrite_qsa_score_pages_bf16_wmma"),
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        );
        assert_eq!(
            paged_qsa_score_kernel("ferrite_w92_qsa_score_pages_bf16_wmma_lds_q"),
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q"
        );
        assert_eq!(
            paged_qsa_score_kernel("ferrite_w92_qsa_score_pages_bf16_wmma_m64"),
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64"
        );
        assert_eq!(
            paged_qsa_preferred_score_kernel(1, 2048),
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        );
        assert_eq!(
            paged_qsa_preferred_score_kernel(4, 8),
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma"
        );

        // 2. C = 1 prefill (T = 128 and T = 2048): keeps ferrite_ple_conv_inject_bf16,
        //    rewrites ExactQsaAttn and kv-only ExactQsaIdxKeyOnly to paged kernels.
        for t in [128usize, 2048] {
            let pf_full = DecodeGraphPlan::build_exact_trunk_prefill_capture_paged(
                &cfg, t, 0, cfg.n_layers, true, false,
            );
            let ple = pf_full
                .steps
                .iter()
                .find(|s| s.phase == PlanPhase::ExactPleConvInject)
                .expect("PLE conv inject");
            assert_eq!(ple.kernel, "ferrite_ple_conv_inject_bf16", "C=1 prefill T={t} keeps non-spec PLE");
            assert_eq!(
                pf_full
                    .steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactQsaAttn
                        && s.kernel == "ferrite_w97_attn_qsa_exact_i8_paged")
                    .count(),
                n_qsa,
                "C=1 prefill T={t}: all 10 QSA layers use paged attention"
            );
            assert!(
                !pf_full
                    .steps
                    .iter()
                    .any(|s| s.kernel == "ferrite_attn_qsa_exact_i8"),
                "no legacy QSA attention left in paged prefill T={t}"
            );

            // Non-final chunk with kv_only_last_layer: Layer 39 bkey update uses paged kernel.
            let pf_kv = DecodeGraphPlan::build_exact_trunk_prefill_capture_paged(
                &cfg, t, 0, cfg.n_layers, false, true,
            );
            assert_eq!(
                pf_kv
                    .steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactQsaIdxKeyOnly
                        && s.kernel == "ferrite_w97_qsa_index_bkey_update_paged_bf16")
                    .count(),
                1,
                "C=1 prefill T={t} kv_only: layer 39 uses paged bkey update"
            );
            assert_eq!(
                pf_kv
                    .steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactQsaAttn
                        && s.kernel == "ferrite_w97_attn_qsa_exact_i8_paged")
                    .count(),
                n_qsa - 1
            );
        }

        // 3. C = 1 decode spec (block_len = 8) and C = 4 batched spec (block_len = 5, 8):
        //    batched spec PLE conv inject, 1 fused GDN spec step per GDN layer,
        //    1 paged QSA attention step per QSA layer, 5 DFlash2 tap gathers, valid ordinals.
        for (c, block_len) in [(1usize, 8usize), (4, 5), (4, 8)] {
            let plan = DecodeGraphPlan::build_exact_trunk_spec_paged(
                &cfg, c, block_len, 0, cfg.n_layers, true,
            );
            for (i, s) in plan.steps.iter().enumerate() {
                assert_eq!(s.ordinal, i, "C={c} B={block_len}: sequential ordinals");
            }
            let ple: Vec<_> = plan
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactPleConvInject)
                .collect();
            assert_eq!(ple.len(), 1);
            assert_eq!(
                ple[0].kernel,
                "ferrite_w97_ple_conv_inject_bf16_spec_batched",
                "C={c} B={block_len}: spec uses batched spec PLE conv inject"
            );
            let gdn: Vec<_> = plan
                .steps
                .iter()
                .filter(|s| s.phase == PlanPhase::ExactGdnRecurrent)
                .collect();
            assert_eq!(gdn.len(), n_gdn, "C={c} B={block_len}: 1 fused GDN spec step per GDN layer");
            assert!(gdn.iter().all(|s| matches!(
                s.kernel,
                "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap"
                    | "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec"
            )));
            assert_eq!(
                plan.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::ExactQsaAttn
                        && s.kernel == "ferrite_w97_attn_qsa_exact_i8_paged")
                    .count(),
                n_qsa,
                "C={c} B={block_len}: all 10 QSA layers use paged attention"
            );
            assert_eq!(
                plan.steps
                    .iter()
                    .filter(|s| s.phase == PlanPhase::DflashTapGather)
                    .count(),
                5,
                "C={c} B={block_len}: 5 DFlash2 tap gathers"
            );
            let lm = plan
                .steps
                .iter()
                .find(|s| s.phase == PlanPhase::ExactLmHead)
                .expect("LM head present");
            if c * block_len > 16 {
                assert_eq!(
                    lm.kernel, "ferrite_lm_head_i8_argmax_batched_t32",
                    "C={c} B={block_len} (T={}): T>16 uses batched_t32 LM head",
                    c * block_len
                );
            }
        }
    }

    /// Tier 3A completion — the KV dtype switch rewrites the exact store and
    /// attention kernels end to end; `KvDtype::I8` stays a no-op so the
    /// default path is bit-identical to before the switch existed.
    #[test]
    fn apply_kv_dtype_switches_exact_store_and_attention() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let mut plan = DecodeGraphPlan::build_exact_trunk(&cfg, 1);
        let store_i8 = plan
            .steps
            .iter()
            .filter(|s| s.kernel == "ferrite_qknorm_rope_kv_store_exact_i8")
            .count();
        let attn_i8 = plan
            .steps
            .iter()
            .filter(|s| s.kernel == "ferrite_attn_qsa_exact_i8")
            .count();
        assert!(
            store_i8 > 0 && attn_i8 > 0,
            "the default exact trunk stores and reads i8 pages"
        );

        // i8 default: untouched.
        plan.apply_kv_dtype(ferrite_kv::KvDtype::I8);
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_qknorm_rope_kv_store_exact_i8")
                .count(),
            store_i8
        );

        // i4r: every exact store emits i4r pages and every exact attention
        // reads them back; no i8 exact page kernel remains.
        plan.apply_kv_dtype(ferrite_kv::KvDtype::I4R);
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_qknorm_rope_kv_store_exact_i8")
                .count(),
            0
        );
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_attn_qsa_exact_i8")
                .count(),
            0
        );
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_qknorm_rope_kv_store_exact_i4r")
                .count(),
            store_i8
        );
        assert_eq!(
            plan.steps
                .iter()
                .filter(|s| s.kernel == "ferrite_attn_qsa_exact_i4r")
                .count(),
            attn_i8
        );
    }

    /// Tier 3A completion — `FERRITE_QSA_KV_DTYPE` defaults to the i8 path.
    #[test]
    fn kv_dtype_from_env_defaults_to_i8() {
        // No test in this workspace sets the variable, so the unset default
        // is observable here without racing the env.
        assert_eq!(ferrite_kv::KvDtype::from_env(), ferrite_kv::KvDtype::I8);
    }

    #[test]
    fn paged_qsa_plan_never_rewrites_to_unpaged_i4r() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let mut paged = DecodeGraphPlan::build_exact_trunk_spec_paged(&cfg, 2, 8, 0, cfg.n_layers, true);
        let paged_attn_count = paged
            .steps
            .iter()
            .filter(|s| s.kernel == "ferrite_w97_attn_qsa_exact_i8_paged")
            .count();
        assert!(paged_attn_count > 0);
        // Even if apply_kv_dtype(I4R) is invoked explicitly on a paged plan,
        // paged kernels remain untouched and never downgrade to unpaged i4r.
        paged.apply_kv_dtype(ferrite_kv::KvDtype::I4R);
        assert_eq!(
            paged
                .steps
                .iter()
                .filter(|s| s.kernel == "ferrite_w97_attn_qsa_exact_i8_paged")
                .count(),
            paged_attn_count
        );
        assert!(!paged
            .steps
            .iter()
            .any(|s| s.kernel == "ferrite_attn_qsa_exact_i4r"
                || s.kernel == "ferrite_qknorm_rope_kv_store_exact_i4r"));
    }

    #[test]
    fn affine_i8_perf_toggles_w88_w90_in_proj_and_w81_t32_t17() {
        let _guard = env_gate_lock();
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        for var in [
            "FERRITE_W88_DENSE_T128",
            "FERRITE_W90_IN_PROJ",
            "FERRITE_W81_T32",
            "FERRITE_W81_T17",
        ] {
            unsafe { std::env::remove_var(var) };
        }
        assert!(!w88_dense_t128_default());
        assert!(w90_in_proj_default());
        assert!(w81_t32_default());
        assert!(!w81_t17_default());

        let affine_opts = ForwardPlanOptions {
            gdn_in_proj_affine_i8: true,
            qsa_qg_proj_affine_i8: true,
            ..ForwardPlanOptions::default()
        };

        // T=8 with affine_i8: ExactGdnInProj & ExactQsaQgProj route to w90 t16.
        let p8 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 8, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p8
            .steps
            .iter()
            .filter(|s| matches!(s.phase, PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj))
            .all(|s| s.kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"));

        // FERRITE_W90_IN_PROJ=0 falls back to k_dense_i8_bf16.
        unsafe { std::env::set_var("FERRITE_W90_IN_PROJ", "0") };
        let p8_off = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 8, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p8_off
            .steps
            .iter()
            .filter(|s| matches!(s.phase, PlanPhase::ExactGdnInProj | PlanPhase::ExactQsaQgProj))
            .all(|s| s.kernel == "ferrite_dense_i8_proj_bf16_batched"));
        unsafe { std::env::remove_var("FERRITE_W90_IN_PROJ") };

        // T=48 with default FERRITE_W81_T32=true uses w81 t64; T=24 stays on batched unless FERRITE_W81_T17=1.
        let p48 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 48, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p48
            .steps
            .iter()
            .filter(|s| matches!(
                s.phase,
                PlanPhase::ExactGdnInProj
                    | PlanPhase::ExactQsaQgProj
                    | PlanPhase::ExactGdnOutProj
                    | PlanPhase::ExactQsaOutProj
                    | PlanPhase::ExactQsaKProj
                    | PlanPhase::ExactQsaVProj
            ))
            .all(|s| s.kernel == "ferrite_w81_dense_i8_proj_bf16_t64"));
        assert!(p48
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactShexpDown)
            .all(|s| s.kernel == "ferrite_w81_dense_i8_proj_f32_t64"));

        let p24 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 24, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p24
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnInProj)
            .all(|s| s.kernel == "ferrite_w90_dense_i8_proj_bf16_wmma_t16"));

        unsafe { std::env::set_var("FERRITE_W81_T17", "1") };
        let p24_t17 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 24, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p24_t17
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnInProj)
            .all(|s| s.kernel == "ferrite_w81_dense_i8_proj_bf16_t64"));
        unsafe { std::env::remove_var("FERRITE_W81_T17") };

        // T=256 uses faster w83 t128 by default; FERRITE_W88_DENSE_T128=1 opts into w88 t128.
        let p256 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 256, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p256
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnInProj)
            .all(|s| s.kernel == "ferrite_w83_dense_i8_proj_bf16_t128"));
        unsafe { std::env::set_var("FERRITE_W88_DENSE_T128", "1") };
        let p256_w88 = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
            &cfg, 256, 0, cfg.n_layers, true, false, false, false, true, true, false, true, false,
            affine_opts,
        );
        assert!(p256_w88
            .steps
            .iter()
            .filter(|s| s.phase == PlanPhase::ExactGdnInProj)
            .all(|s| s.kernel == "ferrite_w88_dense_i8_proj_bf16_t128"));
        unsafe { std::env::remove_var("FERRITE_W88_DENSE_T128") };
    }

    #[test]
    fn per_layer_mixed_precision_moe_routes_i8_and_trellis_independently() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        // Promote L00/L39 full (gate_up + down) and L01/L38 down-only to AffineI8Bf16.
        let gu_mask: u64 = (1u64 << 0) | (1u64 << 39);
        let dn_mask: u64 = (1u64 << 0) | (1u64 << 1) | (1u64 << 38) | (1u64 << 39);
        let opts = ForwardPlanOptions {
            gdn_in_proj_affine_i8: true,
            qsa_qg_proj_affine_i8: true,
            moe_gate_up_i8_mask: gu_mask,
            moe_down_i8_mask: dn_mask,
            ..ForwardPlanOptions::default()
        };

        for &t in &[1usize, 8, 16, 32, 256, 512, 1024, 2048] {
            for &pk_moe in &[false, true] {
                let plan = DecodeGraphPlan::build_exact_trunk_inner_with_w92(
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
                let layer_gu_k = |l: usize| -> &str {
                    plan.steps
                        .iter()
                        .find(|s| s.phase == PlanPhase::ExactMoeGateUp && s.layer == Some(l))
                        .map(|s| s.kernel)
                        .unwrap_or("")
                };
                let layer_dn_k = |l: usize| -> Option<&str> {
                    plan.steps
                        .iter()
                        .find(|s| s.phase == PlanPhase::ExactMoeDown && s.layer == Some(l))
                        .map(|s| s.kernel)
                };
                let layer_fwq_k = |l: usize| -> Option<&str> {
                    plan.steps
                        .iter()
                        .find(|s| s.phase == PlanPhase::ExactMoeGateUpFwq && s.layer == Some(l))
                        .map(|s| s.kernel)
                };

                // Promoted L00/L39 must ALWAYS use AffineI8Bf16 grouped kernels (never pk_moe).
                for &l in &[0usize, 39] {
                    assert!(
                        layer_gu_k(l).starts_with("ferrite_moe_i8_gate_up_grouped_"),
                        "T={t} pk={pk_moe} L{l} gate_up={}",
                        layer_gu_k(l)
                    );
                    assert_eq!(
                        layer_fwq_k(l),
                        Some("ferrite_moe_mid_fwht128_quant_i8"),
                        "T={t} pk={pk_moe} L{l} fwq must use non-split F32 mid epilogue"
                    );
                    let dn = layer_dn_k(l).expect("promoted layer must emit ExactMoeDown");
                    assert!(
                        dn.starts_with("ferrite_moe_i8_down_grouped_"),
                        "T={t} pk={pk_moe} L{l} down={dn}"
                    );
                    if t >= 256 {
                        assert!(dn.ends_with("_bf16"), "T={t} L{l} w84 down must write bf16: {dn}");
                    } else {
                        assert!(dn.ends_with("_f32"), "T={t} L{l} down must write f32: {dn}");
                    }
                }
                // Down-only promoted L01/L38 keep TrellisU4 gate_up + AffineI8Bf16 down.
                for &l in &[1usize, 38] {
                    assert!(
                        !layer_gu_k(l).starts_with("ferrite_moe_i8_")
                            && !layer_gu_k(l).contains("pk_moe"),
                        "T={t} pk={pk_moe} L{l} gate_up should be non-pk TrellisU4, got {}",
                        layer_gu_k(l)
                    );
                    let dn = layer_dn_k(l).expect("down-only promoted layer emits ExactMoeDown");
                    assert!(
                        dn.starts_with("ferrite_moe_i8_down_grouped_"),
                        "T={t} pk={pk_moe} L{l} down={dn}"
                    );
                }
                // Untouched middle layer L16 stays on TrellisU4 (and keeps pk_moe when active).
                if pk_moe && t <= 16 {
                    assert!(
                        layer_gu_k(16).contains("pk_moe"),
                        "T={t} pk=true L16 should retain pk_moe, got {}",
                        layer_gu_k(16)
                    );
                    assert!(layer_dn_k(16).is_none());
                } else {
                    assert!(
                        !layer_gu_k(16).starts_with("ferrite_moe_i8_"),
                        "T={t} L16 gate_up should stay TrellisU4"
                    );
                    assert!(
                        !layer_dn_k(16)
                            .unwrap_or("")
                            .starts_with("ferrite_moe_i8_"),
                        "T={t} L16 down should stay TrellisU4"
                    );
                }
            }
        }
    }
}
