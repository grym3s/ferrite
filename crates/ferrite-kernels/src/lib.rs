//! Compiled `gfx1201` (RDNA 4) HSACO bundle paths and gated kernel manifest.

pub struct KernelBundleSpec {
    pub bundle_name: &'static str,
    pub hsaco_path: Option<&'static str>,
    pub expected_kernels: &'static [&'static str],
}

pub const GFX1201_BUNDLES: &[KernelBundleSpec] = &[
    KernelBundleSpec {
        bundle_name: "ferrite_step_advance",
        hsaco_path: option_env!("FERRITE_STEP_ADVANCE_HSACO"),
        expected_kernels: &["ferrite_step_advance_v1"],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_router_topk",
        hsaco_path: option_env!("FERRITE_ROUTER_TOPK_HSACO"),
        expected_kernels: &[
            "ferrite_router_topk8_fused",
            // Wave 48A — the fused router + grouped-M16 builder twin
            // (w47a_probe leg F: 0.83x at T=8, 0.87x at T=16, 0 diffs on
            // ids/weights + all five descriptor planes; routed at
            // 2 <= T <= 16, T > 16 keeps the two-kernel pair).
            "ferrite_router_topk8_fused_buildgrp",
            // Wave 83 — BF16 WMMA T_TILE=16 wide-prefill router (16x fewer router_w reads).
            "ferrite_w83_router_topk8_wmma_t16",
            // Wave 90 — E=32 BF16 router logits + topk8_buildgrp from logits.
            "ferrite_w90_router_scores_e32_bf16",
            "ferrite_w90_router_topk8_buildgrp_from_logits",
            // Wave 91 — Fused BF16 WMMA router + topk8 + grouped-M16 builder.
            "ferrite_w91_router_topk8_wmma_fused_buildgrp",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_gdn_recurrent",
        hsaco_path: option_env!("FERRITE_GDN_RECURRENT_HSACO"),
        expected_kernels: &[
            "ferrite_gdn_recurrent_k128_v128",
            "ferrite_gdn_recurrent_exact",
            "ferrite_gdn_recurrent_exact_spec",
            // Wave 48A — the E = 32 / grid.x = 1 snap7 twin for the
            // multi-seq spec verify (w48a_probe leg G: 0.378x at
            // C = 4 / T = 32, 0 byte diffs; the C = 1 chain keeps the
            // E = 16 manifest kernel, where the twin loses 1.42x).
            "ferrite_gdn_recurrent_exact_spec_e32",
            // Wave 40A — the anchor-replay COMMIT kernel: ONE launch
            // replays t = 0..n_commit[seq]-1 from the pre-step anchor and
            // writes S_n in place (the spec verify writes ZERO state).
            "ferrite_gdn_recurrent_exact_commit",
            // Wave 58A D1 — the ctrl-slot restore twins: the rollback
            // gathers read n_commit[seq] from the device ctrl slot, so ONE
            // fixed graph structure serves every n_commit[0..C]
            // combination (capture on call 2, zero recaptures after).
            "ferrite_w58_spec_restore_state",
            "ferrite_w58_spec_restore_conv",
            "ferrite_w58_spec_restore_ple",
            // Wave 58A D3 — the conv+recurrent SPEC fold (probe-only until
            // w58a_probe leg F wins; the snap7 body + inline conv phase).
            "ferrite_w58_gdn_conv_recurrent_spec",
            // Wave 59A D2 — the 2-exchange recurrent shape (PROBE-ONLY
            // twin: the w58 fold with the recurrent phase re-bodied to the
            // 1-thread-1-row-half compute shape — ONE lane^1
            // exchange per dot instead of a 5-step wave butterfly;
            // promotion rule: multi-run B/A <= 0.96 + 0 spills + trace).
            "ferrite_w59_gdn_conv_recurrent_spec_2ex",
            "ferrite_gdn_norm_gate_had_i8",
            // Wave 30B — grid.z multiseq companions (batched decode):
            // one parallel launch folds the C serial per-seq launches.
            "ferrite_gdn_recurrent_exact_multiseq",
            "ferrite_gdn_norm_gate_had_i8_batched",
            // Wave 71B — fused conv + recurrent + gated RMSNorm + FWHT-128 +
            // quant_i8 spec kernel (grid = (n_v, 1, C), block = 256).
            "ferrite_w71_gdn_conv_recurrent_norm_gate_had_spec",
            // Wave 81 — register-resident fused GDN prefill kernel for arbitrary
            // T (8-token LDS tiling while holding state in VGPRs across all T)
            // + Phase 2 128-CTA split-V-row GDN prefill across all 64 CUs.
            "ferrite_w81_gdn_prefill_fused",
            "ferrite_w81_gdn_prefill_splitv",
            // Wave 90 — FP16-snapshot spec conv+recurrent+norm_gate_had + restore.
            "ferrite_w90_gdn_conv_recurrent_norm_gate_had_spec_fp16snap",
            "ferrite_w90_gdn_spec_restore_state_fp16snap",
            // Wave 97 — Slot-mapped PLE speculative rollback restore.
            "ferrite_w97_spec_restore_ple_slots",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_moe_iqr_fused",
        hsaco_path: option_env!("FERRITE_MOE_IQR_FUSED_HSACO"),
        expected_kernels: &["ferrite_moe_iqr_gate_up_silu_had_i8", "ferrite_moe_w4nl_down_i8"],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_attn_qsa_decode",
        hsaco_path: option_env!("FERRITE_ATTN_QSA_DECODE_HSACO"),
        expected_kernels: &[
            "ferrite_attn_qsa_decode_h256_gqa8_bs4_i8",
            "ferrite_attn_qsa_exact_i8",
            "ferrite_attn_qsa_exact_i8_multiseq",
            // Tier 3A — i4r (rotated 4-bit) exact QSA attention read path:
            // serial, 4-wave split-KV (FERRITE_QSA_SPLITKV4=1), and multiseq.
            "ferrite_attn_qsa_exact_i4r",
            "ferrite_w79c_attn_qsa_exact_i4r_splitkv4",
            "ferrite_attn_qsa_exact_i4r_multiseq",
            // Wave 79C — 4-wave split-KV exact QSA attention (`FERRITE_QSA_SPLITKV4=1`,
            // block 128, ~4.1 KiB static LDS, 0 spills): parallelizes the 512-page
            // inner loop across 4 Wave32 warps for long-context (35K-640K) decode.
            "ferrite_w79c_attn_qsa_exact_i8_splitkv4",
            // Wave 81 — GQA-8 shared-KV exact causal QSA attention (`grid=(2, T)`,
            // block 256, double-buffered 4.1 KiB LDS, 8x less KV DRAM for prefill).
            "ferrite_w81_attn_qsa_exact_gqa8_i8",
            // Wave 81 Phase 2 — 4-wave BF16-WMMA GQA-8 exact causal QSA attention
            // (`grid=(2, T)`, block 128, 18.9 KiB LDS, exact int8->bf16 WMMA).
            "ferrite_w81_attn_qsa_exact_gqa8_wmma_i8",
            // Wave 81 Phase 3 — zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair kernel
            // (`grid=(2, ceil(T/8))`, block 128, 0 B LDS, load_tr_b128 + ballot dedup).
            "ferrite_w81_attn_qsa_pair_i8",
            // Wave 83 — split-KV zero-LDS BQ=2 GQA-8 f16-WMMA QSA pair + combine for T<=16 decode.
            "ferrite_w83_attn_qsa_pair_splitkv_i8",
            "ferrite_w83_attn_qsa_pair_splitkv_combine",
            // Wave 88 — LDS-staged Q-fragment BQ=2 GQA-8 f16-WMMA QSA pair (<=160 VGPRs, 0 spills).
            "ferrite_w88_attn_qsa_pair_i8_lds",
            // Wave 97 — Dynamic paged shared-pool QSA attention kernels.
            "ferrite_w97_attn_qsa_exact_i8_paged",
            "ferrite_w97_attn_qsa_splitkv4_i8_paged",
            "ferrite_w97_attn_qsa_pair_splitkv_i8_paged",
            "ferrite_w97_attn_qsa_exact_gqa8_wmma_i8_paged",
            "ferrite_w97_attn_qsa_pair_i8_lds_paged",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_dflash2",
        hsaco_path: option_env!("FERRITE_DFLASH2_HSACO"),
        expected_kernels: &["ferrite_dflash2_couple_verify", "ferrite_dflash2_tap_gather", "ferrite_spec_state_restore", "ferrite_spec_state_restore_seqs"],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_hc_norm_quant",
        hsaco_path: option_env!("FERRITE_HC_NORM_QUANT_HSACO"),
        expected_kernels: &[
            "ferrite_hc_read_rmsnorm_had_i8",
            "ferrite_hc_write_residual",
            "ferrite_hc_write_residual_f32",
            "ferrite_hc_grouped_rmsnorm_f32",
            "ferrite_hc_down_inj_fp8",
            "ferrite_hc_up_mix_quant_i8",
            "ferrite_hc_write_residual_tok",
            "ferrite_hc_write_residual_f32_tok",
            // Wave 32B — batched weight-sharing HC gate companions
            // (T_TILE = 8; each FP8 weight row read ONCE per tile):
            "ferrite_hc_down_inj_fp8_batched",
            "ferrite_hc_up_mix_quant_i8_batched",
            // Wave 51A — the batched BF16 WMMA HC gate twins (T >= 8):
            // each E4M3 weight matrix read ONCE per 16-token tile at the
            // native 16x16x16 BF16 WMMA rate (grid (17/16, ceil(T/16))).
            "ferrite_hc_down_inj_fp8_wmma",
            "ferrite_hc_up_mix_quant_i8_wmma",
            // Wave 81 Phase 2 — dual-16-token (T_TILE = 32) BF16 WMMA HC gate twins
            // + coalesced-LDS N_TILE=64 down_inj twin for wide prefill (T > 32).
            "ferrite_w81_hc_down_inj_fp8_wmma_t32",
            "ferrite_w81_hc_down_inj_fp8_wmma_lds",
            "ferrite_w81_hc_up_mix_quant_i8_wmma_t32",
            // Wave 83 — K-sliced (kTKT=64) T_TILE=64 wide-prefill HC down + up WMMA twins.
            "ferrite_w83_hc_down_inj_fp8_wmma_t64",
            "ferrite_w83_hc_up_mix_quant_i8_wmma_t64",
            // Wave 84 — PF2/PF3 HC prefill pipeline (prep -> down_inj -> up_mix -> quant).
            "ferrite_w84_hc_pf2_prep_fp8",
            "ferrite_w84_hc_down_inj_pf2",
            "ferrite_w84_hc_up_mix_pf3",
            "ferrite_w84_hc_quant_rows_i8",
            // Wave 85 — Balanced PF2 down + K-split reduce + PF4 fused up_mix/FWHT/i8.
            "ferrite_w85_hc_pf2_prep_fp8",
            "ferrite_w85_hc_down_inj_pf2_bal",
            "ferrite_w85_hc_down_reduce",
            "ferrite_w85_hc_up_mix_pf4_quant_i8",
            // Wave 87 — OutNorm elimination (scale-only norm + nonorm PF2 down & PF4 up_mix).
            "ferrite_w87_hc_grouped_rmsnorm_scale_only",
            "ferrite_w87_hc_down_inj_pf2_bal_nonorm",
            "ferrite_w87_hc_up_mix_pf4_quant_i8_nonorm",
            // Wave 88 — Folded norm_w into w_down/w_inj during prep + epilogue-scaled PF2 down.
            "ferrite_w88_hc_pf2_prep_fp8_norm",
            "ferrite_w88_hc_down_inj_pf2_bal_folded",
            // Wave 40A — the fused down + up HC read pair (grid (T, 49),
            // block 512; one N staging, in-block z recompute, bit-exact
            // verbatim folds). Routed by the measured T = 32 winner.
            "ferrite_hc_down_up_fused_fp8_i8",
            // Wave 56A leg H — the ticket-coupled fused HC read (grid
            // (33, ceil(T/16)), block 256; the down_inj_wmma A half +
            // up_mix_wmma B half verbatim, arrive/depart barrier).
            // Routed by the measured T = 8 winner (B/A 0.804-0.809).
            "ferrite_w56_hc_read_fused",
            // Wave 71A — 3-phase fused write+grouped_rmsnorm+hc_read (BF16
            // and F32-slots) in ONE ticket-coupled launch, eliminating 79
            // AQL barrier boundaries per step at T=4..8, 16..32.
            "ferrite_w71_hc_write_bf16_norm_read_fused",
            "ferrite_w71_hc_write_f32_norm_read_fused",
            // Wave 75D — next-layer MALL/L2 prefetch twins (`FERRITE_MALL_PREFETCH=1`).
            "ferrite_w75_hc_write_bf16_norm_read_fused_pf",
            "ferrite_w75_hc_write_f32_norm_read_fused_pf",
            // Wave 90 — 64-CU fused write+norm+hc_read twins (BF16 and F32 slots).
            "ferrite_w90_hc_write_bf16_norm_read_fused_64cu",
            "ferrite_w90_hc_write_f32_norm_read_fused_64cu",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_wmma_moe",
        hsaco_path: option_env!("FERRITE_WMMA_MOE_HSACO"),
        expected_kernels: &["ferrite_wmma_moe_i8_16x16x16"],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_wmma_fp8_gemm",
        hsaco_path: option_env!("FERRITE_WMMA_FP8_GEMM_HSACO"),
        expected_kernels: &[
            "ferrite_wmma_fp8_gemm_64cu",
            "ferrite_wmma_moe_trellis_u4_i8",
            "ferrite_moe_trellis_u4_gate_up_exact_i8",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_qsa_usel_prefill",
        hsaco_path: option_env!("FERRITE_QSA_USEL_PREFILL_HSACO"),
        expected_kernels: &[
            "ferrite_qsa_usel_prefill_gqa8_i8",
            // Wave 92 — G=16 union selector + 8-wave cooperative i8->f16 GQA8 + guarded BQ=2 fallback.
            "ferrite_w92_usel_build_g16",
            "ferrite_w92_attn_usel_gqa8_i8",
            "ferrite_w92_attn_usel_fallback_pair_i8",
            // Wave 97 — Dynamic paged shared-pool union-tiled sparse QSA prefill.
            "ferrite_w97_attn_usel_gqa8_i8_paged",
            "ferrite_w97_attn_usel_fallback_pair_i8_paged",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_lm_head",
        hsaco_path: option_env!("FERRITE_LM_HEAD_HSACO"),
        expected_kernels: &["ferrite_lm_head_i8_argmax", "ferrite_lm_head_w4_vocab", "ferrite_lm_head_i8_argmax_batched",
        // Wave 39C — the scalar sudot4 batched twin, REGISTERED for the
        // width routing (T <= 16: the adjacent A/B measured it 2.0x faster
        // than the WMMA kernel at T = 4/8 and equal at T = 16; the WMMA
        // kernel keeps T > 16 at 1.16x).
        "ferrite_lm_head_i8_argmax_batched_scalar",
        // Wave 55A — the dual-M-tile (T_TILE = 32) LM head twin, routed
        // for T > 16 (the 508 MB vocab plane read ONCE at T = 32).
        "ferrite_lm_head_i8_argmax_batched_t32",
        // Wave 75B — the two-stage screened nibble-plane LM head: the
        // load-time i8 -> 4+4 nibble repack, the stage-1 screen (hi plane
        // only, Wave 76A) and the stage-2 exact pass (survivor scoring
        // from the original i8 plane, scalar-twin chain verbatim, chunk
        // skip via the screen's per-(token, chunk) max upper).
        "ferrite_repack_i8_to_bitplanes",
        "ferrite_lm_head_i8p_screen",
        "ferrite_lm_head_i8p_exact",
        // Wave 87 — On-GPU stage-2 greedy argmax fold ([T, n_chunks] -> [T]).
        "ferrite_w87_lm_head_reduce_argmax",
        // Wave 88 — On-GPU stage-2 top-64 + argmax fold ([T, n_chunks] -> [T, 64] & [T]).
        "ferrite_w88_lm_head_reduce_topk64"],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_qknorm_rope_kv",
        hsaco_path: option_env!("FERRITE_QKNORM_ROPE_KV_HSACO"),
        expected_kernels: &[
            "ferrite_qknorm_rope_kv_store_i8",
            "ferrite_qknorm_rope_kv_store_i4r",
            "ferrite_qknorm_rope_kv_store_exact_i8",
            "ferrite_qknorm_rope_kv_store_exact_i8_multiseq",
            // Tier 3A completion — exact i4r (rotated 4-bit) KV store twins
            // for the FERRITE_QSA_KV_DTYPE=i4r serving path (same launch
            // contracts as the i8 twins, zero-spill).
            "ferrite_qknorm_rope_kv_store_exact_i4r",
            "ferrite_qknorm_rope_kv_store_exact_i4r_multiseq",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_gdn_conv_scan",
        hsaco_path: option_env!("FERRITE_GDN_CONV_SCAN_HSACO"),
        expected_kernels: &[
            "ferrite_gdn_conv1d_silu",
            "ferrite_gdn_conv1d_silu_exact",
            "ferrite_gdn_conv1d_silu_exact_spec",
            "ferrite_gdn_conv1d_silu_exact_multiseq",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_wmma_moe_down",
        hsaco_path: option_env!("FERRITE_WMMA_MOE_DOWN_HSACO"),
        expected_kernels: &[
            "ferrite_wmma_moe_w4nl_down_i8",
            "ferrite_moe_trellis_u4_down_exact_i8",
            "ferrite_zero_f32_buf",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_dense_trunk",
        hsaco_path: option_env!("FERRITE_DENSE_TRUNK_HSACO"),
        expected_kernels: &[
            "ferrite_dense_i8_proj_bf16",
            "ferrite_shexp_i8_gate_up_silu_had",
            "ferrite_dense_bf16_proj",
            "ferrite_dense_trellis_u5_proj_bf16",
            "ferrite_dense_i8_proj_f32",
            "ferrite_shexp_gate_sigmoid_bf16",
            // Wave 30A — batched weight-sharing companions (T_TILE = 8):
            // each reads every weight row ONCE for a tile of up to 8 tokens
            // instead of once per token (grid.y = ceil(T / 8)).
            "ferrite_dense_i8_proj_bf16_batched",
            "ferrite_dense_i8_proj_f32_batched",
            // Wave 39C — the pre-38C scalar sudot4 batched bf16 twin,
            // REGISTERED for the Wave 39C crossover routing (out_dim 512
            // always; out_dim 2048 at T <= 8) and the adjacent A/B probe.
            // The f32 scalar twin stays probe-only (ExactShexpDown routes
            // WMMA at every batched width).
            "ferrite_dense_i8_proj_bf16_batched_scalar",
            "ferrite_shexp_i8_gate_up_silu_had_batched",
            // Wave 52A D3 — the fused gate+gate_up twin (in-kernel scalar,
            // bit-exact vs the gate + batched pair; 40 launches/step gone).
            "ferrite_shexp_i8_gate_up_silu_had_fused",
            "ferrite_dense_trellis_u5_proj_bf16_batched",
            // Wave 34A — the TT = 16 trellis twin (grid.y = ceil(T / 16);
            // every trellis column decodes ONCE at T = 16).
            "ferrite_dense_trellis_u5_proj_bf16_batched_t16",
            // Wave 37A — the unified BF16 WMMA TrellisU5 projection
            // (T = 2..16 in ONE pass; grid.y = ceil(T / 16) = 1 for every
            // production width).
            "ferrite_dense_trellis_u5_proj_bf16_wmma",
            // Wave 55A — the dual-M-tile (T_TILE = 32) TrellisU5 WMMA
            // twin, routed for T > 16 (grid.y = ceil(T / 32) = 1 at
            // T = 32; every trellis code span read ONCE per workgroup).
            "ferrite_dense_trellis_u5_proj_bf16_wmma_t32",
            // Wave 66A / 67A — unit-tiled 1280-B SWAR TrellisU5 repack & WMMA
            // kernels (`ferrite_w66_trellis_u5_wmma` routed for T <= 16 including
            // T=1; `ferrite_w66_trellis_u5_wmma_t32` routed for T > 16).
            "ferrite_w66_repack_trellis_u5_unit",
            "ferrite_w66_trellis_u5_wmma",
            "ferrite_w66_trellis_u5_wmma_t32",
            // Wave 81 Phase 2 — wide-prefill T_TILE = 64 dense i8 & TrellisU5 WMMA twins.
            "ferrite_w81_dense_i8_proj_bf16_t64",
            "ferrite_w81_dense_i8_proj_f32_t64",
            "ferrite_w81_trellis_u5_wmma_t64",
            // Wave 83 — IqrPre one-shot TrellisU5 decode + 128x128 kGroupM=8 dense i8 WMMA
            // + BF16 WMMA ab_proj + T_TILE=64 shexp gate_up.
            "ferrite_w83_trellis_u5_decode_i8",
            "ferrite_w83_dense_i8_proj_bf16_t128",
            "ferrite_w83_dense_i8_proj_f32_t128",
            "ferrite_w83_dense_i8_rowscale_bf16_t128",
            "ferrite_w83_dense_bf16_proj_wmma_t32",
            "ferrite_w83_shexp_i8_gate_up_silu_had_t64",
            // Wave 88 — LDS-staged 64x128 dense i8 WMMA twins (<=128 VGPRs, 0 bank conflicts).
            "ferrite_w88_dense_i8_proj_bf16_t128",
            "ferrite_w88_dense_i8_proj_f32_t128",
            "ferrite_w88_dense_i8_rowscale_bf16_t128",
            // Wave 90 — T_TILE=16 dense i8 & QSA KV WMMA twins.
            "ferrite_w90_dense_i8_proj_bf16_wmma_t16",
            "ferrite_w90_qsa_kv_proj_i8_bf16_wmma_t16",
            // Wave 91 — T_TILE=16 shared-expert & dense BF16 WMMA twins.
            "ferrite_w91_shexp_gate_up_silu_wmma_t16",
            "ferrite_w91_shexp_fwht_down_f32_wmma_t16",
            "ferrite_w91_dense_bf16_proj_wmma_t16",
        ],
    },
    KernelBundleSpec {
        bundle_name: "ferrite_wmma_moe_grouped",
        hsaco_path: option_env!("FERRITE_WMMA_MOE_GROUPED_HSACO"),
        expected_kernels: &[
            "ferrite_wmma_moe_trellis_grouped_m16",
            "ferrite_wmma_moe_w4nl_down_grouped_m16",
        ],
    },
    // Wave 25A — the DFlash2 5-layer block-drafter kernels. This bundle adds
    // EXACTLY 5 kernels (manifest total: 42 -> 47 across 17 bundles; the
    // gfx1201_backend count tests derive from GFX1201_BUNDLES and were not
    // touched).
    KernelBundleSpec {
        bundle_name: "ferrite_dflash2_drafter",
        hsaco_path: option_env!("FERRITE_DFLASH2_DRAFTER_HSACO"),
        expected_kernels: &[
            "ferrite_dflash_rmsnorm_bf16",
            "ferrite_dflash_qknorm_rope_h128",
            "ferrite_dflash_cross_self_attn_h128",
            "ferrite_dflash_swiglu_bf16",
            "ferrite_dflash_draft_head_u2_argmax",
            // Wave 28B adds 9 performance kernels (bundle 5 -> 14):
            // batched-T GEMM (with residual-add and K/V split-output
            // fusions), fused rmsnorm+quant and swiglu+quant, the GPU
            // partial fold, and the t7/r4 batched draft heads. Failed
            // experiments (r2/t4/r2h/r4c/d8/r4g/r5/r2f) were removed.
            "ferrite_dflash_fwht_quant_i8",
            "ferrite_dflash_affine_i8_gemm",
            "ferrite_dflash_add_bf16",
            "ferrite_dflash_copy_bf16",
            "ferrite_dflash_draft_head_u2_argmax_t7",
            "ferrite_dflash_affine_i8_gemm_t8",
            "ferrite_dflash_draft_head_u2_argmax_r4",
            "ferrite_dflash_partial_fold",
            "ferrite_dflash_rmsnorm_quant_i8",
            "ferrite_dflash_swiglu_quant_i8",
            // Wave 33B adds 6 kernels (bundle 14 -> 20): the plain bf16
            // GEMM for the conv coefficient projections and the selector's
            // hidden_projection, the standalone dflash_conv, the batched
            // draft head with per-chunk top-16, the global top-16 merge,
            // the barrier-free rank-based top-16 fold and the greedy
            // dflash_select walk.
            "ferrite_dflash_bf16_gemm_t8",
            "ferrite_dflash_conv_bf16",
            "ferrite_dflash_draft_head_u2_topk_r4",
            "ferrite_dflash_topk_merge",
            "ferrite_dflash_select",
            "ferrite_dflash_topk_rank",
            // Wave 35B adds 1 kernel (bundle 20 -> 21): the DraftHeadQ2
            // logit_rerank_i8 candidate rescoring against output.weight.
            "ferrite_dflash_rerank_i8",
            // Wave 39A adds 2 kernels (bundle 21 -> 23): the batched-C
            // draft head (ONE weight pass for all C * 7 mask rows,
            // bit-identical per row to draft_head_u2_topk_r4) and the
            // batched-C selector walk (one block per sequence).
            "ferrite_dflash_draft_head_u2_topk_r4_batch",
            "ferrite_dflash_select_seqs",
            // Wave 40B adds 1 kernel (bundle 23 -> 24): the batched bf16
            // GEMM with the t_chunks weight-pass loop. The affine_i8_gemm_t8
            // gained a t_chunks parameter in place (no manifest change); the
            // low-VGPR batched-C draft head LOST the adjacent e2e A/B and
            // was removed before merge (keep rule: ship only winners).
            "ferrite_dflash_bf16_gemm_t32",
            // Wave 46A promotes the Wave 45B EXACT INT8 WMMA trunk twin to
            // production routing (batch drafts with C >= 2 default to it at
            // mask 0x1f): REGISTERED (bundle 24 -> 25, manifest 102 -> 103).
            "ferrite_w45_dflash_i8_wmma",
            // Wave 75A adds 2 kernels (bundle 25 -> 27, manifest 139 -> 141):
            // listed-vocab draft heads (24K base + 1K dynamic context rows).
            "ferrite_dflash_draft_head_u2_topk_r4_listed",
            "ferrite_dflash_draft_head_u2_topk_r4_batch_listed",
            // Wave 87 — GQA-8 shared-KV double-buffered LDS cross+self attention.
            "ferrite_w87_dflash_cross_self_attn_gqa8_h128",
            // Wave 89 — GQA-8 split-KV cross+self attention + combine/FWHT/i8.
            "ferrite_w89_dflash_cross_self_attn_gqa8_splitkv",
            "ferrite_w89_dflash_splitkv_combine_fwht_i8",
            // Wave 90 — Fused conv_proj+prep+quant_i8, conv+add+rmsnorm, and zero-LDS conv+had+quant_i8.
            "ferrite_w90_dflash_conv_proj_prep_quant_i8",
            "ferrite_w90_dflash_conv_add_rmsnorm",
            "ferrite_w90_dflash_conv_had_quant_i8",
        ],
    },
    // Wave 26A — the zero-spill GPU Layer-1 PLE kernels. This bundle adds
    // EXACTLY 4 kernels (manifest total: 47 -> 51 across 18 bundles; the
    // gfx1201_backend count tests derive from GFX1201_BUNDLES and were not
    // touched).
    KernelBundleSpec {
        bundle_name: "ferrite_ple_gpu",
        hsaco_path: option_env!("FERRITE_PLE_GPU_HSACO"),
        expected_kernels: &[
            "ferrite_ple_fwht_quant_i8",
            "ferrite_ple_ngram_gather_bf16",
            "ferrite_ple_gate_bf16",
            "ferrite_ple_conv_inject_bf16",
            "ferrite_ple_conv_inject_bf16_multiseq",
            // Wave 97 — Slot-mapped batched speculative PLE conv+inject with inline pre-step snapshot.
            "ferrite_w97_ple_conv_inject_bf16_spec_batched",
        ],
    },
    // Wave 26B — the zero-spill EXACT TrellisU4 grouped-M16 MoE kernels
    // (gate_up with the fwht128 + per-token int8 quantization epilogue, and
    // the down projection that reads each expert's codes ONCE for up to 16
    // routed tokens). This bundle adds EXACTLY 2 kernels (manifest total:
    // 51 -> 53 across 19 bundles; the gfx1201_backend manifest-count test
    // constants were bumped 51 -> 53 to match).
    KernelBundleSpec {
        bundle_name: "ferrite_moe_trellis_grouped_exact",
        hsaco_path: option_env!("FERRITE_MOE_TRELLIS_GROUPED_EXACT_HSACO"),
        expected_kernels: &[
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact",
            // Wave 37A — the 8-wave split-K twin (block 256 = four column
            // waves x two K halves; same grid, same ABI).
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_8w",
            // Wave 50A — the wide-grid decoupled gate_up twins (block 128;
            // wg32 = two 16-column waves x two K quarters, wg16 = one
            // column wave x four K quarters) + the L2-resident fwht128 +
            // quant_i8 epilogue kernel. The T = 8 spec-verify route:
            // w50a_probe leg D1 measured wg32 0.960-0.979x and wg16
            // 0.937-0.951x at T8-G45 / T8-G45-u3 (two runs each); wg16's
            // four-quarter fold drifts the grouped rollback legs past the
            // noise band, so the 2-quarter wg32 carries the route.
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32",
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg16",
            "ferrite_moe_mid_fwht128_quant_i8",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact",
            // Wave 58A D2 — the 96-VGPR occupancy-cliff twins (probe-only
            // until a multi-run A/B win promotes them; the readelf audit
            // measures every one at 0 B private / 0 spills): the
            // launch-bounds variants (min-blocks is a hint — the gate
            // re-pins the real numbers), the down u32 word-offset re-body
            // (77 VGPR), the down unroll-reversal twin (75 VGPR) and the
            // gate_up NCOLF + u32-x trim (95 VGPR, the cliff-crossing
            // candidate).
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_lb3",
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_lb4",
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_trim",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_u32",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_u32_lb3",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_u32_lb4",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_nu",
            // Wave 60A — the D2 twins (probe-only until a multi-run A/B
            // win; the gate audits them for 0 B private / 0 spills): the
            // N_TILE = 128 down twin and the persistent/compacted gate_up +
            // down pair (grid.y = P, stride-walk of the dense active-group
            // range -> zero empty workgroups while n_groups >= P).
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_n128",
            "ferrite_moe_trellis_u4_gate_up_grouped_m16_exact_wg32_persist",
            "ferrite_moe_trellis_u4_down_grouped_m16_exact_persist",
            // Wave 65A — Stage 1 unit-tiled 1024-B layout + sudot4/red16/rot
            // dot_run MoE kernels (registered for hsaco gate; production routes
            // remain unchanged in Stage 1).
            "ferrite_w65_repack_trellis_u4_unit",
            "ferrite_w65_moe_dotrun_gate_up",
            "ferrite_w65_moe_dotrun_down",
            // Wave 75D — K-tile MALL/L2 prefetch twins (`FERRITE_MALL_PREFETCH=1`) and
            // persistent single-launch MoE tail kernels (`FERRITE_PK_MOE=1`).
            "ferrite_w75_moe_dotrun_gate_up_pf",
            "ferrite_w75_moe_dotrun_down_pf",
            "ferrite_pk_moe_u4_t8",
            "ferrite_pk_moe_u4_t8_pf",
            // Wave 81 Phase 2 — KW=1, RTB=4 wide-prefill MoE gate_up twins (64 cols/block,
            // zero split-K barriers, half x_i8 reads vs KW=2 for T >= 64).
            "ferrite_w81_moe_dotrun_gu_kw1",
            "ferrite_w81_moe_dotrun_gu_kw1_pf",
            // Wave 82 — M=64 (NT=4 x 16-row tiles) wide-prefill KW=1, RTB=4 MoE pair
            // (T >= 256, 8 KiB wave-private LDS, zero workgroup barriers, MALL prefetch).
            "ferrite_w82_moe_dotrun_gu_m64",
            "ferrite_w82_moe_dotrun_dn_m64",
            // Wave 83 — M=128 (NT=8) double-buffered, w=A/x=B 0-shfl wide-prefill MoE trio.
            "ferrite_w83_moe_build_groups_m128_fast",
            // Wave 99 — 1024-thread vectorized hardware-LDS-atomic M=128 MoE group builder.
            "ferrite_w99_moe_build_groups_m128_atomic",
            "ferrite_w83_moe_dotrun_gu_m128",
            "ferrite_w83_moe_dotrun_dn_m128",
            // Wave 84 — Wide-prefill split-GU bf16 + SiLU/FWHT/i8 + atomic-down MoE quintet.
            "ferrite_w84_moe_dotrun_gu_m128_split_bf16",
            "ferrite_w84_moe_dotrun_gu_m64_split_bf16",
            "ferrite_w84_moe_gu_bf16_silu_fwht128_quant_i8",
            "ferrite_w84_moe_dotrun_dn_m128_atomic",
            "ferrite_w84_moe_dotrun_dn_m64_atomic",
            // Wave 85 — Zero-atomic BF16-slot MoE down-projection (M=128 / M=64).
            "ferrite_w85_moe_dotrun_dn_m128_bf16",
            "ferrite_w85_moe_dotrun_dn_m64_bf16",
            // Wave 88 — Split-bf16 GU, non-temporal BF16-slot DN, and packed-BF16 atomic DN.
            "ferrite_w88_moe_dotrun_gu_m128_split_bf16",
            "ferrite_w88_moe_dotrun_dn_m128_bf16_nt",
            "ferrite_w88_moe_dotrun_dn_m128_pk_bf16_atomic",
            // Wave 92 — Low-T (1..=16) persistent MoE tail + prefetch dotrun gate_up/down.
            "ferrite_w92_pk_moe_u4_lowt",
            "ferrite_w92_moe_dotrun_gate_up",
            "ferrite_w92_moe_dotrun_down",
        ],
    },
    // Wave 27B — the on-GPU MoE group builder + fused HC-write/RMSNorm
    // kernels. This bundle adds EXACTLY 3 kernels (manifest total:
    // 53 -> 56 across 20 bundles; the gfx1201_backend manifest-count test
    // constants still say 53 and are owned by a sibling wave — NOT touched
    // here).
    KernelBundleSpec {
        bundle_name: "ferrite_perf_fused",
        hsaco_path: option_env!("FERRITE_PERF_FUSED_HSACO"),
        expected_kernels: &[
            "ferrite_moe_build_groups_m16",
            // Wave 55A D3 — the 16-slot-chunk builder twin for the
            // T > 16 route (bit-exact descriptor arrays vs the manifest).
            "ferrite_moe_build_groups_m16_t32",
            // Wave 81 Phase 2 — O(n_slots/256) wave-segmented exact counting-sort
            // builder for wide prefill (T > 32, bit-exact vs ferrite_moe_build_groups_m16).
            "ferrite_w81_moe_build_groups_m16_fast",
            // Wave 82 — M=64 wide-prefill exact counting-sort group builder (T >= 256).
            "ferrite_w82_moe_build_groups_m64_fast",
            "ferrite_hc_write_and_grouped_rmsnorm",
            "ferrite_hc_write_f32_and_grouped_rmsnorm",
            // Wave 32B — the deterministic zero-atomic MoE slot-plane
            // writers (ascending k = 0..top_k-1 fold of moe_slot_f32):
            "ferrite_hc_write_residual_f32_tok_slots",
            "ferrite_hc_write_f32_and_grouped_rmsnorm_slots",
            // Wave 83 — 1-CTA/token 4-branch slot-fold write + grouped RMSNorm (4x less moe_slot_f32 DRAM).
            "ferrite_w83_hc_write_f32_and_grouped_rmsnorm_slots_1cta",
            // Wave 84 — Combined-buffer (shexp+moe atomic) 1-CTA HC write + grouped RMSNorm & L0/L39 writer.
            "ferrite_w84_hc_write_f32_combined_rmsnorm_1cta",
            "ferrite_w84_hc_write_residual_f32_combined",
            // Wave 85 — Nontemporal BF16-slot HC writers (1-CTA RMSNorm + L0/L39 residual).
            "ferrite_w85_hc_write_bf16_slots_rmsnorm_1cta",
            "ferrite_w85_hc_write_residual_bf16_slots",
            // Wave 86 — GPU [T, hidden] -> [T, hc_m, hidden] bf16 hc_enter broadcast.
            "ferrite_w86_hc_enter_broadcast_bf16",
            // Wave 87 — Cached scale-only 1-CTA HC writers (zero norm_w / out_norm_bf16).
            "ferrite_w87_hc_write_bf16_slots_scale_1cta",
            "ferrite_w87_hc_write_attn_scale_1cta",
            // Wave 88 — Non-temporal BF16-slot reader 1-CTA scale-only HC writer.
            "ferrite_w88_hc_write_bf16_slots_scale_1cta_nt",
        ],
    },
    // Wave 80 — Real Qwen4-35B-A3B QSA block indexer (zero-spill, Wave32):
    // query RMSNorm+RoPE, streaming 4-token block-key update, ReLU block-key
    // scorer, and exact 4-pass 8-bit radix top-512 page selector.
    KernelBundleSpec {
        bundle_name: "ferrite_qsa_indexer",
        hsaco_path: option_env!("FERRITE_QSA_INDEXER_HSACO"),
        expected_kernels: &[
            "ferrite_qsa_qk_proj_bf16",
            "ferrite_qsa_qk_proj_bf16_wmma",
            "ferrite_w83_qsa_qk_proj_bf16_wmma_t64",
            "ferrite_qsa_index_qnorm_rope_bf16",
            "ferrite_qsa_index_bkey_update_bf16",
            "ferrite_qsa_score_pages_bf16",
            "ferrite_qsa_score_pages_bf16_wmma",
            "ferrite_qsa_select_top512",
            "ferrite_w83_qsa_select_top512_local",
            "ferrite_w83_qsa_select_top512_merge",
            "ferrite_w84_qsa_select_top512_1024",
            // Wave 92 — Chunked/merged/sampled top-512 selectors & LDS-Q / M=64 WMMA page scorers.
            "ferrite_w92_qsa_select_chunk_top512",
            "ferrite_w92_qsa_select_merge_top512",
            "ferrite_w92_qsa_select_wide_sampled",
            "ferrite_w92_qsa_score_pages_bf16_wmma_lds_q",
            "ferrite_w92_qsa_score_pages_bf16_wmma_m64",
            // Wave 97 — Dynamic paged shared-pool QSA block-key update & page scorers.
            "ferrite_w97_qsa_index_bkey_update_paged_bf16",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_lds_q",
            "ferrite_w97_qsa_score_pages_paged_bf16_wmma_m64",
        ],
    },
    // Wave 81 Phase 3 — C=64 chunked WY BF16-WMMA GDN prefill pipeline
    // (`prep -> kkt -> scan`, 1 MiB scratch, 64 CTAs saturating all 64 CUs).
    KernelBundleSpec {
        bundle_name: "ferrite_gdn_chunk_wy",
        hsaco_path: option_env!("FERRITE_GDN_CHUNK_WY_HSACO"),
        expected_kernels: &[
            "ferrite_w81_gdn_wy_prep_c64",
            "ferrite_w81_gdn_wy_kkt_c64",
            "ferrite_w81_gdn_wy_scan_c64",
            // Wave 88 — 4-CTA split-V (32 V-rows/CTA) C=64 WY scan.
            "ferrite_w88_gdn_wy_scan_c64_v4",
        ],
    },
    // Ferrite v0.3 Tier 2 — the on-device LoRA side branch (FP32 v1,
    // cooperative Wave32 FP8 v1, and zero-master-weight stochastic FP8
    // Micro-TTT update v1 in `ferrite_lora_side_branch.hip`). The plan
    // tape routes active adapter projections through `PlanPhase::LoraSideBranch`;
    // idle carries zero steps and pays zero overhead.
    KernelBundleSpec {
        bundle_name: "ferrite_lora_side_branch",
        hsaco_path: option_env!("FERRITE_LORA_SIDE_BRANCH_HSACO"),
        expected_kernels: &[
            "ferrite_lora_side_branch_v1",
            "ferrite_lora_fp8_side_branch_v1",
            "ferrite_lora_fp8_ttt_update_v1",
            "ferrite_lora_fp8_pre_lm_head_v1",
            "ferrite_lora_fp8_resident_v1",
            "ferrite_lora_fp8_resid_ttt_v1",
        ],
    },
    // Module #2: Direct-HIP RDNA 4 hardware BVH8 sparse attention block indexer
    // (`ferrite_rt_qsa_bvh8.hip`). Fuses hardware ray-box pruning, Wave32
    // coalesced BF16 scoring, and in-LDS Top-512 selection with zero
    // intermediate `scores_f32` buffer.
    KernelBundleSpec {
        bundle_name: "ferrite_rt_qsa_bvh8",
        hsaco_path: option_env!("FERRITE_RT_QSA_BVH8_HSACO"),
        expected_kernels: &["ferrite_rt_qsa_bvh8_select_top512_v1"],
    },
    // Module #4A: Native RDNA 4 2:4 structured-sparse SWMMAC FP8 (K=32, 630 TFLOPS)
    // and INT4 (K=64, 1,220 TOPS) GEMM kernels (`ferrite_swmmac_24_sparse.hip`),
    // drop-in ABI compatible with `ferrite_wmma_fp8_gemm_64cu`.
    KernelBundleSpec {
        bundle_name: "ferrite_swmmac_24_sparse",
        hsaco_path: option_env!("FERRITE_SWMMAC_24_SPARSE_HSACO"),
        expected_kernels: &[
            "ferrite_swmmac_24_fp8_gemm_64cu",
            "ferrite_swmmac_24_iu4_gemm_64cu",
            "ferrite_swmmac_24_fp8_gemm_bf16_64cu",
            "ferrite_swmmac_24_iu4_gemm_bf16_64cu",
        ],
    },
    // Module #3: Zero-PCIe-wall activation-shipped hybrid R9700 <-> Zen 5 MoE bridge
    // (`ferrite_hybrid_moe_bridge.hip`): 4 KiB activation ship, bounded wall-clock
    // wait+fold, and bit-exact 4-bit LUT SwiGLU GPU kernels.
    KernelBundleSpec {
        bundle_name: "ferrite_hybrid_moe_bridge",
        hsaco_path: option_env!("FERRITE_HYBRID_MOE_BRIDGE_HSACO"),
        expected_kernels: &[
            "ferrite_hybrid_moe_ship_act_v1",
            "ferrite_hybrid_moe_wait_fold_v1",
            "ferrite_hybrid_moe_lut4_gate_up_v1",
            "ferrite_hybrid_moe_lut4_down_v1",
        ],
    },
    // Module #4B: Autonomous GPU hardware-doorbell self-enqueuing HSA AQL graph
    // (`ferrite_gpu_autonomous_aql.hip`): 32-lane Wave32 parallel AQL packet emitter
    // + direct CU hardware CP doorbell ring + autonomous early exit.
    KernelBundleSpec {
        bundle_name: "ferrite_gpu_autonomous_aql",
        hsaco_path: option_env!("FERRITE_GPU_AUTONOMOUS_AQL_HSACO"),
        expected_kernels: &[
            "ferrite_aql_moe_expert_worker_v1",
            "ferrite_aql_moe_router_cpu_v1",
            "ferrite_aql_moe_router_autonomous_v1",
            "ferrite_aql_moe_mega_worker_v1",
            "ferrite_aql_moe_router_mega_v1",
        ],
    },
    // Per-layer mixed-precision AffineI8Bf16 grouped MoE kernels
    // (`ferrite_moe_i8_grouped_exact.hip`): zero-spill INT8 WMMA gate_up + down
    // across M=16/64/128 (f32 and bf16 slot outputs).
    KernelBundleSpec {
        bundle_name: "ferrite_moe_i8_grouped_exact",
        hsaco_path: option_env!("FERRITE_MOE_I8_GROUPED_EXACT_HSACO"),
        expected_kernels: &[
            "ferrite_moe_i8_gate_up_grouped_m16",
            "ferrite_moe_i8_gate_up_grouped_m64",
            "ferrite_moe_i8_gate_up_grouped_m128",
            "ferrite_moe_i8_down_grouped_m16_f32",
            "ferrite_moe_i8_down_grouped_m64_f32",
            "ferrite_moe_i8_down_grouped_m128_f32",
            "ferrite_moe_i8_down_grouped_m64_bf16",
            "ferrite_moe_i8_down_grouped_m128_bf16",
        ],
    },
];
