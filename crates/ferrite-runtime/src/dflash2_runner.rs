//! Wave 28B — the exact 5-layer DFlash2 block-drafter runner (live gfx1201).
//!
//! DFlash2 geometry verified from the `.rad` container census
//! (Qwen4-35B-A3B DFlash2 `.rad` container):
//! 5 drafter layers (`dflash.blk.0..4`), hidden 2048, 16 query heads /
//! 2 KV heads (GQA 8), head_dim 128, FFN 6144, `block_size = 8` (1 anchor +
//! 7 mask rows, `mask_token_id = 248077`), sliding window 2048, causal draft
//! block, NeoX RoPE theta 1e7, rms eps 1e-6, taps from trunk layers
//! [19, 23, 27, 31, 35] concatenated ascending into `dflash.fc` (k=10240).
//! All dense projections (`fc`, `attn_q/k/v/output`, `ffn_gate_up/down`) are
//! `affine/fwht128` i8 codes + per-128 bf16 row scales; the norms are plain
//! bf16 gains with `wadd = 0` (the drafter norm weights are unshifted); the draft head is AffineU2F16
//! (u2 codes, f16 scales, u8 zeros, `w = (code - zero) * scale`).
//!
//! Forward flow implemented here (context + query block passes,
//! restricted to the Wave 25A/28B kernel surface — the
//! container's `*_conv_*` and `sel_*` tensors belong to the conv/selector
//! variant and are out of scope for this greedy runner):
//!
//! * context pass (`ingest_context_taps`): quantize the tap concat ->
//!   `dflash.fc` -> `dflash.hidden_norm` -> per-layer `attn_k`/`attn_v` ->
//!   k_norm + NeoX RoPE -> append K/V into the sliding window.
//! * query pass (`draft_7_tokens`): rows = [emb(anchor), emb(mask) x 7];
//!   per layer: `attn_norm` -> q/k/v projections -> `q_norm`/`k_norm` +
//!   RoPE -> causal cross+self attention over [context keys, block keys] ->
//!   `attn_output` -> bf16 residual add -> `ffn_norm` -> `ffn_gate_up` ->
//!   swiglu -> `ffn_down` -> bf16 residual add. Final `dflash.norm` ->
//!   `ferrite_dflash_draft_head_u2_argmax_t7` (Wave 28B batched head; the
//!   Wave 25A `ferrite_dflash_draft_head_u2_argmax` stays byte-identical for the
//!   parity bench) -> host partial reduce -> the 7
//!   greedy drafted token ids from mask rows 1..7 (the anchor at
//!   offset 0 is already chosen and only conditions the rest).
//!
//! Zero steady-state allocations: bindings and scratch are resolved/carved
//! once at startup; every step enqueues fixed kernels over pre-carved
//! device planes.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use ferrite_hal::arena::VramArenaPlanner;
use ferrite_hal::hip_ffi::{
    launch_kernel, HipEventGuard, HipFunction, HipGraphExecGuard, HipRuntime, HipStreamCaptureMode,
    HipStreamGuard, PinnedHost,
};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_hal::HalError;
use ferrite_weights::rad::{plane_role, RadContainer, RadFileEntry};
use ferrite_weights::WeightUploadPlan;

use crate::draft_vocab::{DraftVocab, DRAFT_VOCAB_MAX_LISTED};
use crate::gfx1201_backend::LoadedKernelTable;
use crate::grammar::QWEN4_VOCAB_SIZE;

/// Drafter hidden size (`draft.hidden_size`).
pub const DF_HIDDEN: usize = 2048;
/// Query heads (`draft.num_attention_heads`).
pub const DF_N_Q: usize = 16;
/// KV heads (`draft.num_key_value_heads`).
pub const DF_N_KV: usize = 2;
/// Head dim (`draft.head_dim`).
pub const DF_HEAD: usize = 128;
/// FFN intermediate width (`draft.intermediate_size`).
pub const DF_N_FF: usize = 6144;
/// Sliding window (`draft.sliding_window`).
pub const DF_WINDOW: usize = 2048;
/// Block rows: 1 anchor + 7 mask slots (`draft.block_size`).
pub const DF_BLOCK: usize = 8;
/// Wave 84 / Wave 88: maximum context tokens ingested per wide prefill batch call.
pub const INGEST_PREFILL_MAX_T: usize = 2048;
/// Drafter layers (`draft.num_hidden_layers`).
pub const DF_LAYERS: usize = 5;
/// `dflash.fc` K = n_taps * hidden (taps [19,23,27,31,35] ascending).
pub const DF_K_FC: usize = 10240;
/// Full vocab (`draft.vocab_size`).
pub const DF_VOCAB: usize = 248320;
/// `draft.rms_norm_eps`.
pub const DF_EPS: f32 = 1e-6;
/// Drafter norms use the plain gain (`wadd = 0`, verified from
/// the live `.rad` container).
pub const DF_WADD: f32 = 0.0;
/// `draft.rope_theta`.
pub const DF_ROPE_THETA: f32 = 1.0e7;
/// 1 / sqrt(head_dim).
pub const DF_ATTN_SCALE: f32 = 0.08838834764831845;
/// Draft-head partial-argmax chunks (ceil(vocab / 32)).
pub const DF_N_CHUNKS: usize = (DF_VOCAB + 31) / 32;
/// Wave 44B: the promoted top-k draft head uses 16-row chunks
/// (ceil(vocab / 16)); its 32-wide partial lists keep ranks 16..31
/// unfilled (id = -1), which the merge skips. The argmax path keeps
/// the 32-row DF_N_CHUNKS geometry.
pub const DF_N_TOPK_CHUNKS: usize = (DF_VOCAB + 15) / 16;
/// Wave 28B: chunks folded per GPU reduce (host reads ceil(chunks/fold)
/// values per token instead of all chunks).
pub const DF_FOLD: usize = 100;
/// Folded partial count per token.
pub const DF_N_FOLDS: usize = (DF_N_CHUNKS + DF_FOLD - 1) / DF_FOLD;
/// Wave 45B: WMMA trunk routing site bits (see
/// [`Dflash2Runner::set_wmma_trunk`]). W45_NONE marks a launch that is never
/// routed (the context-phase fc GEMM).
pub const W45_Q: u32 = 0;
pub const W45_KV: u32 = 1;
pub const W45_O: u32 = 2;
pub const W45_GU: u32 = 3;
pub const W45_DN: u32 = 4;
/// Wave 52B: the batched-ingest `dflash.fc` GEMM site (k = 10240, out =
/// 2048). The scalar `affine_gemm` streams the 21 MiB weight plane once per
/// row; the WMMA twin reads it once per 16-row token tile, so the batched
/// ingest routes through it when `M >= 4` and the WMMA trunk is armed.
pub const W45_FC: u32 = 5;
pub const W45_NONE: u32 = 31;
/// Wave 46A: the production default WMMA trunk mask for batch drafts
/// (C >= 2, T >= 16): all five trunk GEMM sites. Wave 45B measured the
/// batched trunk 3.064 -> 1.722 ms (1.78x) and the total C=4 draft
/// 7.347 -> 5.929 ms (1.24x) at this mask, with verified outputs
/// bit-exact (draft proposals may differ on late near-ties).
pub const W45_BATCH_MASK: u32 = 0x1f;
/// Precomputed RoPE cos/sin table capacity in positions. ponytail: 16384
/// positions (8 MiB); a longer context needs a bigger table or on-demand
/// extension — out of scope for the 28B runner.
pub const DF_ROPE_POS: usize = 16384;
/// Wave 33B — `dflash_conv` kernel width (`draft.conv_kernel_size`).
pub const DF_CONV_TAPS: usize = 2;
/// Wave 33B — conv group size (`draft.conv_group_size`); NG = hidden/group.
pub const DF_CONV_GROUP: usize = 16;
/// Wave 33B — groups a conv half spans (2048 / 16 = 128).
pub const DF_CONV_NG: usize = DF_HIDDEN / DF_CONV_GROUP;
/// Wave 33B — coefficient row width the conv-projection GEMM emits
/// (`[2, taps, NG]` per token: prepare's set, then finish's).
pub const DF_CONV_COEF: usize = 2 * DF_CONV_TAPS * DF_CONV_NG;
/// Wave 33B — selector codebook rank (`draft.selector_rank`).
pub const DF_SEL_RANK: usize = 256;
/// Wave 33B — candidates kept per position (`draft.selector_top_k`).
pub const DF_SEL_K: usize = 16;
/// Wave 35B — coarse top-R feeding the DraftHeadQ2 rerank
/// (`kRerankR = 32`). Rescoring is exact,
/// so a wider set can only find more of the exact top-16.
pub const DF_RERANK_R: usize = 32;
/// Wave 36B — per-chunk partial width emitted by `draft_head_u2_topk_r4`.
/// Wave 44B moved the head to 16-row vocab chunks; Wave 48B narrowed the
/// partial lists to 16: a 16-row chunk holds at most 16 of the exact global
/// top-32, so the 32-wide padding was provably dead weight. Halving the
/// width halves head write + merge read traffic; the merge kernel already
/// parameterizes pw (bit-exact merge A/B in the e2e bench).
pub const DF_TOPK_PW: usize = 16;
/// Wave 36B — stage-1 merge windows (blocks per token row) of the
/// two-stage parallel top-k merge.
pub const DF_MERGE_G: usize = 64;
/// Wave 61B — window count of the ROUTED two-stage top-k merge (C=1 and the
/// batched C-sequence draft). G=8 measured the best total with the wave-
/// bitonic Stage-1 body: the stage-2 rank pool is 8*32 = 256 entries (14 us)
/// while G=16 pays 512 (70 us); adjacent A/B 0.182 vs 0.220 ms at C=1 and
/// 0.341 vs 0.422 ms at C=4, all byte-identical.
pub const DF_MERGE_TS_G: usize = 8;
/// Wave 39A — max sequences in one batched draft (`--batch-seqs` cap).
pub const DF_MAX_BATCH_SEQS: usize = 4;
/// Wave 48B — Stage B batched-head routing default once the adjacent A/B
/// promotes the 14-row batched head (set true only on a measured win;
/// `FERRITE_BATCH_HEAD=0/1` always overrides).
/// Wave 48B MEASURED: the re-bodied batch kernel (routed body over grid.y
/// 7-row windows) is byte-exact vs the 4 per-sequence launches and 0.964x
/// adjacent at 28 rows (3.809 vs 3.952 ms avg, min 3.644 vs 3.769; co-resident
/// serving + 48A contention), with 4x fewer launches and one fixed launch sequence
/// for the draft tape. Promoted on that win (the <0.90 gate was for the
/// single-weight-pass premise; the batch14 twin that tested it measured
/// 1.074x and stays probe-only).
const BATCH_HEAD_PROMOTED: bool = true;
/// Wave 39A — total mask rows in one batched draft (`DF_MAX_BATCH_SEQS * 7`).
pub const DF_BATCH_ROWS: usize = DF_MAX_BATCH_SEQS * (DF_BLOCK - 1);
/// Total scratch cap (window K/V 10 MiB + rope tables 8 MiB + draft-head
/// partials 8 MiB + Wave 35B selector partials 28 MiB (32-wide) +
/// transients).
pub const DF_SCRATCH_CAP: usize = 80 * 1024 * 1024;
/// Wave 39A — batch-draft staging cap (part planes 2 x 28 rows x 7760 x 32
/// f32 = 53 MiB + sel_h 112 KiB + selector planes + Wave 40B batched trunk
/// planes ~17 MiB). Wave 44B: the promoted 16-row-chunk head doubles the
/// partial planes (2 x 28 x 15520 x 32 f32 = 106 MiB), so the cap is 128 MiB.
pub const DF_BATCH_SCRATCH_CAP: usize = 128 * 1024 * 1024;

/// Runner errors (fail-closed).
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("hal: {0}")]
    Hal(#[from] HalError),
    #[error("bindings: {0}")]
    Bindings(String),
    #[error("geometry: {0}")]
    Geometry(String),
    #[error("position {0} past the precomputed rope table (capacity {1})")]
    PositionOutOfRange(usize, usize),
}

/// One `affine/fwht128` weight: device addresses of the i8 codes plane and
/// the per-128 bf16 row-scale plane.
#[derive(Clone, Copy, Debug)]
pub struct AffinePlane {
    pub codes: u64,
    pub scales: u64,
}

/// One drafter layer's device tensors.
#[derive(Clone, Copy, Debug)]
pub struct Dflash2Layer {
    pub attn_norm: u64,
    pub attn_q_norm: u64,
    pub attn_k_norm: u64,
    pub attn_q: AffinePlane,
    pub attn_k: AffinePlane,
    pub attn_v: AffinePlane,
    pub attn_output: AffinePlane,
    pub ffn_norm: u64,
    pub ffn_gate_up: AffinePlane,
    pub ffn_down: AffinePlane,
    /// Wave 33B — conv coefficient projection `[DF_CONV_COEF, DF_HIDDEN]`
    /// bf16 and the `[2, DF_CONV_TAPS, DF_HIDDEN]` base kernels (prepare
    /// half at rows [0, taps*hidden), finish half above).
    pub attn_conv_proj: u64,
    pub attn_conv_base: u64,
    pub ffn_conv_proj: u64,
    pub ffn_conv_base: u64,
}

/// The AffineU2F16 draft head: packed u2 codes, f16 scales, u8 zeros.
#[derive(Clone, Copy, Debug)]
pub struct DraftHeadPlanes {
    pub codes: u64,
    pub scales: u64,
    pub zeros: u64,
}

/// Resolved device pointers for every `dflash.*` tensor. Works with BOTH the
/// full [`WeightUploadPlan`] and a filtered `dflash.*`-only plan: resolution
/// is by placement name, never by position in the plan.
#[derive(Clone, Debug)]
pub struct Dflash2Bindings {
    pub fc: AffinePlane,
    pub hidden_norm: u64,
    pub norm: u64,
    pub layers: [Dflash2Layer; DF_LAYERS],
    pub draft_head: DraftHeadPlanes,
    /// Wave 33B — the candidate selector: `[DF_SEL_RANK, DF_HIDDEN]` bf16
    /// hidden projection and the `[DF_VOCAB, DF_SEL_RANK]` bf16 predecessor
    /// and successor codebooks.
    pub sel_proj: u64,
    pub sel_pred: u64,
    pub sel_succ: u64,
    /// Wave 35B — the target's `output.weight` head (`AffineI8Bf16`:
    /// `[DF_VOCAB, DF_HIDDEN]` i8 codes + `[DF_VOCAB, DF_HIDDEN/128]` bf16
    /// scales) for the DraftHeadQ2 candidate rerank. `None` when the upload
    /// plan carries no `output.weight` (filtered `dflash.*`-only plans):
    /// the selector then consumes the coarse top-16 directly when `w_lm` is absent.
    pub lm_head: Option<AffinePlane>,
}

impl Dflash2Bindings {
    /// Resolve every `dflash.*` device pointer from `vram_base + placement
    /// vram_offset + plane sub-offset`, validating each plane's byte length
    /// against the census geometry (fail-closed).
    pub fn resolve(
        rad: &RadContainer,
        plan: &WeightUploadPlan,
        vram_base: u64,
    ) -> Result<Self, RuntimeError> {
        let by_name: HashMap<&str, &ferrite_weights::WeightPlacement> = plan
            .placements
            .iter()
            .filter(|p| p.name.starts_with("dflash."))
            .map(|p| (p.name.as_str(), p))
            .collect();

        fn plane(
            rad: &RadContainer,
            by_name: &HashMap<&str, &ferrite_weights::WeightPlacement>,
            vram_base: u64,
            name: &str,
            role: &str,
            expect_bytes: usize,
        ) -> Result<u64, RuntimeError> {
            let p = *by_name
                .get(name)
                .ok_or_else(|| RuntimeError::Bindings(format!("{name}: absent from the plan")))?;
            let off = p
                .vram_offset
                .ok_or_else(|| RuntimeError::Bindings(format!("{name}: not VRAM-resident")))?;
            let e: RadFileEntry = rad.entry_raw(p.entry_idx);
            let enc = rad.encoding_raw(e.enc);
            for i in 0..e.n_planes as usize {
                if plane_role(&enc.plane[i]) != role {
                    continue;
                }
                let pl = rad.plane_raw(e.plane_first + i as u64);
                if pl.bytes as usize != expect_bytes {
                    return Err(RuntimeError::Bindings(format!(
                        "{name}[{role}]: plane is {} B, expected {expect_bytes} B",
                        pl.bytes
                    )));
                }
                let sub = pl
                    .offset
                    .checked_sub(e.offset)
                    .ok_or_else(|| RuntimeError::Bindings(format!("{name}[{role}]: plane precedes entry")))?;
                return Ok(vram_base + off + sub);
            }
            Err(RuntimeError::Bindings(format!(
                "{name}: no {role:?} plane"
            )))
        }

        let affine = |name: &str, codes_bytes: usize, scale_bytes: usize| -> Result<AffinePlane, RuntimeError> {
            Ok(AffinePlane {
                codes: plane(rad, &by_name, vram_base, name, "codes", codes_bytes)?,
                scales: plane(rad, &by_name, vram_base, name, "scale", scale_bytes)?,
            })
        };
        let gain = |name: &str, bytes: usize| plane(rad, &by_name, vram_base, name, "codes", bytes);

        let fc = affine("dflash.fc.weight", DF_K_FC * DF_HIDDEN, DF_HIDDEN * (DF_K_FC / 128) * 2)?;
        let hidden_norm = gain("dflash.hidden_norm.weight", DF_HIDDEN * 2)?;
        let norm = gain("dflash.norm.weight", DF_HIDDEN * 2)?;

        let mut layers = [Dflash2Layer {
            attn_norm: 0,
            attn_q_norm: 0,
            attn_k_norm: 0,
            attn_q: AffinePlane { codes: 0, scales: 0 },
            attn_k: AffinePlane { codes: 0, scales: 0 },
            attn_v: AffinePlane { codes: 0, scales: 0 },
            attn_output: AffinePlane { codes: 0, scales: 0 },
            ffn_norm: 0,
            ffn_gate_up: AffinePlane { codes: 0, scales: 0 },
            ffn_down: AffinePlane { codes: 0, scales: 0 },
            attn_conv_proj: 0,
            attn_conv_base: 0,
            ffn_conv_proj: 0,
            ffn_conv_base: 0,
        }; DF_LAYERS];
        for l in 0..DF_LAYERS {
            let b = format!("dflash.blk.{l}.");
            layers[l] = Dflash2Layer {
                attn_norm: gain(&format!("{b}attn_norm.weight"), DF_HIDDEN * 2)?,
                attn_q_norm: gain(&format!("{b}attn_q_norm.weight"), DF_HEAD * 2)?,
                attn_k_norm: gain(&format!("{b}attn_k_norm.weight"), DF_HEAD * 2)?,
                attn_q: affine(
                    &format!("{b}attn_q.weight"),
                    DF_HIDDEN * DF_HIDDEN,
                    DF_HIDDEN * (DF_HIDDEN / 128) * 2,
                )?,
                attn_k: affine(
                    &format!("{b}attn_k.weight"),
                    DF_N_KV * DF_HEAD * DF_HIDDEN,
                    DF_N_KV * DF_HEAD * (DF_HIDDEN / 128) * 2,
                )?,
                attn_v: affine(
                    &format!("{b}attn_v.weight"),
                    DF_N_KV * DF_HEAD * DF_HIDDEN,
                    DF_N_KV * DF_HEAD * (DF_HIDDEN / 128) * 2,
                )?,
                attn_output: affine(
                    &format!("{b}attn_output.weight"),
                    DF_HIDDEN * DF_HIDDEN,
                    DF_HIDDEN * (DF_HIDDEN / 128) * 2,
                )?,
                ffn_norm: gain(&format!("{b}ffn_norm.weight"), DF_HIDDEN * 2)?,
                ffn_gate_up: affine(
                    &format!("{b}ffn_gate_up.weight"),
                    2 * DF_N_FF * DF_HIDDEN,
                    2 * DF_N_FF * (DF_HIDDEN / 128) * 2,
                )?,
                ffn_down: affine(
                    &format!("{b}ffn_down.weight"),
                    DF_HIDDEN * DF_N_FF,
                    DF_HIDDEN * (DF_N_FF / 128) * 2,
                )?,
                attn_conv_proj: gain(
                    &format!("{b}attn_conv_proj.weight"),
                    DF_CONV_COEF * DF_HIDDEN * 2,
                )?,
                attn_conv_base: gain(
                    &format!("{b}attn_conv_base"),
                    2 * DF_CONV_TAPS * DF_HIDDEN * 2,
                )?,
                ffn_conv_proj: gain(
                    &format!("{b}ffn_conv_proj.weight"),
                    DF_CONV_COEF * DF_HIDDEN * 2,
                )?,
                ffn_conv_base: gain(
                    &format!("{b}ffn_conv_base"),
                    2 * DF_CONV_TAPS * DF_HIDDEN * 2,
                )?,
            };
        }

        let draft_head = DraftHeadPlanes {
            codes: plane(
                rad,
                &by_name,
                vram_base,
                "dflash.draft_head.weight",
                "codes",
                DF_VOCAB * DF_HIDDEN / 4,
            )?,
            scales: plane(
                rad,
                &by_name,
                vram_base,
                "dflash.draft_head.weight",
                "scale",
                DF_VOCAB * (DF_HIDDEN / 128) * 2,
            )?,
            zeros: plane(
                rad,
                &by_name,
                vram_base,
                "dflash.draft_head.weight",
                "zero",
                DF_VOCAB * (DF_HIDDEN / 128),
            )?,
        };

        Ok(Self {
            fc,
            hidden_norm,
            norm,
            layers,
            draft_head,
            sel_proj: gain("dflash.sel_proj.weight", DF_SEL_RANK * DF_HIDDEN * 2)?,
            sel_pred: gain("dflash.sel_pred", DF_VOCAB * DF_SEL_RANK * 2)?,
            sel_succ: gain("dflash.sel_succ", DF_VOCAB * DF_SEL_RANK * 2)?,
            lm_head: {
                // Wave 35B: optional target head. A plan without
                // `output.weight` (dflash.*-only) keeps None; a plan with
                // it binds the i8 codes + bf16 scale planes fail-closed.
                let lm: HashMap<&str, &ferrite_weights::WeightPlacement> = plan
                    .placements
                    .iter()
                    .filter(|p| p.name == "output.weight")
                    .map(|p| (p.name.as_str(), p))
                    .collect();
                if lm.is_empty() {
                    None
                } else {
                    Some(AffinePlane {
                        codes: plane(
                            rad,
                            &lm,
                            vram_base,
                            "output.weight",
                            "codes",
                            DF_VOCAB * DF_HIDDEN,
                        )?,
                        scales: plane(
                            rad,
                            &lm,
                            vram_base,
                            "output.weight",
                            "scale",
                            DF_VOCAB * (DF_HIDDEN / 128) * 2,
                        )?,
                    })
                }
            },
        })
    }
}

/// Pre-carved transient planes (device addresses; the caller owns the
/// backing [`ferrite_hal::hip_ffi::VramBuffer`]).
#[derive(Clone, Debug)]
pub struct Dflash2Scratch {
    pub x: u64,
    pub h: u64,
    pub c: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub attn: u64,
    pub o: u64,
    pub gu: u64,
    pub ffn: u64,
    /// Rotated-i8 staging for the widest K (fc input 10240).
    pub qi8: u64,
    pub qs: u64,
    /// Rotated-i8 staging for the attention output (2048).
    pub ai8: u64,
    pub as_: u64,
    /// Rotated-i8 staging for the FFN mid (6144).
    pub fi8: u64,
    pub fs: u64,
    pub win_k: [u64; DF_LAYERS],
    pub win_v: [u64; DF_LAYERS],
    pub cos: u64,
    pub sin: u64,
    pub pos: u64,
    pub slot: u64,
    pub pmax: u64,
    pub pid: u64,
    /// Wave 28B: GPU-folded partials (DF_BLOCK * DF_N_FOLDS each).
    pub fmax: u64,
    pub fid: u64,
    /// Wave 33B: conv coefficient plane [DF_BLOCK, DF_CONV_COEF] bf16.
    pub coef: u64,
    /// Wave 33B: selector planes — hidden_projection [7, DF_SEL_RANK] bf16,
    /// candidate ids / logits [7, DF_SEL_K] (post-rerank) — Wave 35B: the
    /// merge emits [7, DF_RERANK_R] coarse candidates when a rerank follows,
    /// per-chunk top-DF_RERANK_R partials [7, DF_N_CHUNKS * DF_RERANK_R],
    /// and the walked draft [7] i32.
    pub hp: u64,
    pub cand_val: u64,
    pub cand_id: u64,
    pub part_val: u64,
    pub part_id: u64,
    pub stage_val: u64,
    pub stage_id: u64,
    pub sel_out: u64,
    /// Wave 42B: device-read draft scalars [ctx_len u32, anchor i32]. The
    /// attention and selector kernels read these through a pointer so a
    /// captured hipGraph tape stays valid while the values change per call
    /// (the H2D crosses OUTSIDE the graph, the replay reads the new VRAM).
    pub meta: u64,
    /// Wave 44B: fixed block-embedding staging plane [DF_BLOCK, DF_HIDDEN]
    /// bf16. The caller's block-emb pointer changes between generations;
    /// the draft entry points copy it here (one async D2D OUTSIDE the
    /// hipGraph tape) so every pointer frozen INSIDE the capture is
    /// runner-fixed and the graph is captured at most once per entry point.
    pub blk: u64,
    /// Wave 70C: 5-layer context-ingest descriptor table [5 * 8] u64
    /// (k_codes, k_scales, v_codes, v_scales, k_norm, win_k, win_v, k_dst).
    pub ing_desc: u64,
    /// Wave 75A: listed draft-vocab ID table [DRAFT_VOCAB_MAX_LISTED] i32.
    pub draft_vocab_ids: u64,
    /// Wave 84: widened position & slot staging for wide prefill ingest
    /// (`INGEST_PREFILL_MAX_T` tokens each, contiguous `[pos, slot]`).
    pub ing_pos: u64,
    pub ing_slot: u64,
    /// Wave 89: split-KV GQA-8 attention scratch planes
    /// (`[4, DF_BLOCK, 16, 128]` f32 = 256 KiB and `[4, DF_BLOCK, 16, 2]` f32 = 4 KiB).
    pub attn_part_o: u64,
    pub attn_part_ml: u64,
}

impl Dflash2Scratch {
    /// Carve every transient off `planner` (aligned, frozen by the caller).
    pub fn carve(base: u64, planner: &mut VramArenaPlanner) -> Result<Self, RuntimeError> {
        let mut slice = |bytes: usize| -> Result<u64, RuntimeError> {
            Ok(base + planner.carve_bytes(bytes, 256)?.byte_offset as u64)
        };
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let x = slice(bf(DF_BLOCK, DF_HIDDEN))?;
        let h = slice(bf(DF_BLOCK, DF_HIDDEN))?;
        let c = slice(bf(INGEST_PREFILL_MAX_T, DF_HIDDEN))?;
        let q = slice(bf(DF_BLOCK, DF_N_Q * DF_HEAD))?;
        let k = slice(bf(DF_BLOCK, DF_N_KV * DF_HEAD))?;
        let v = slice(bf(DF_BLOCK, DF_N_KV * DF_HEAD))?;
        let attn = slice(bf(DF_BLOCK, DF_N_Q * DF_HEAD))?;
        let o = slice(bf(DF_BLOCK, DF_HIDDEN))?;
        let gu = slice(
            bf(DF_BLOCK, 2 * DF_N_FF)
                .max(DF_LAYERS * 2 * INGEST_PREFILL_MAX_T * DF_N_KV * DF_HEAD * 2),
        )?;
        let ffn = slice(bf(DF_BLOCK, DF_N_FF))?;
        let qi8 = slice(INGEST_PREFILL_MAX_T * DF_K_FC)?;
        let qs = slice(INGEST_PREFILL_MAX_T * (DF_K_FC / 128) * 4)?;
        let ai8 = slice(DF_BLOCK * DF_HIDDEN)?;
        let as_ = slice(DF_BLOCK * (DF_HIDDEN / 128) * 4)?;
        let fi8 = slice(DF_BLOCK * DF_N_FF)?;
        let fs = slice(DF_BLOCK * (DF_N_FF / 128) * 4)?;
        let mut win_k = [0u64; DF_LAYERS];
        let mut win_v = [0u64; DF_LAYERS];
        for l in 0..DF_LAYERS {
            win_k[l] = slice(bf(DF_WINDOW + DF_BLOCK, DF_N_KV * DF_HEAD))?;
            win_v[l] = slice(bf(DF_WINDOW + DF_BLOCK, DF_N_KV * DF_HEAD))?;
        }
        let cos = slice(DF_ROPE_POS * 64 * 4)?;
        let sin = slice(DF_ROPE_POS * 64 * 4)?;
        let pos = slice(128)?;
        let slot = pos + (DF_BLOCK * 4) as u64;
        let meta = pos + 64;
        let pmax = slice(DF_BLOCK * DF_N_CHUNKS * 4)?;
        let pid = slice(DF_BLOCK * DF_N_CHUNKS * 4)?;
        // One contiguous region so the host reads both in a single D2H.
        let fmax = slice(2 * DF_BLOCK * DF_N_FOLDS * 4)?;
        let fid = fmax + (DF_BLOCK * DF_N_FOLDS * 4) as u64;
        // Wave 33B: conv coefficients + the selector's planes.
        let coef = slice(bf(DF_BLOCK, DF_CONV_COEF))?;
        let hp = slice(bf(DF_BLOCK - 1, DF_SEL_RANK))?;
        // Wave 35B: cand_* holds the coarse top-DF_RERANK_R rows when the
        // rerank follows (the rerank narrows them in place to DF_SEL_K);
        // the no-lm_head path merges straight to DF_SEL_K-wide rows.
        let cand_w = DF_RERANK_R.max(DF_SEL_K);
        let cand_val = slice((DF_BLOCK - 1) * cand_w * 4)?;
        let cand_id = slice((DF_BLOCK - 1) * cand_w * 4)?;
        let part_val = slice((DF_BLOCK - 1) * DF_N_TOPK_CHUNKS * (DF_TOPK_PW + 1) * 4)?;
        let part_id = slice((DF_BLOCK - 1) * DF_N_TOPK_CHUNKS * DF_TOPK_PW * 4)?;
        // Wave 36B: two-stage merge staging — DF_MERGE_G window lists of
        // DF_RERANK_R per row.
        let stage_val = slice((DF_BLOCK - 1) * DF_MERGE_G * DF_RERANK_R * 4)?;
        let stage_id = slice((DF_BLOCK - 1) * DF_MERGE_G * DF_RERANK_R * 4)?;
        let sel_out = slice((DF_BLOCK - 1) * 4)?;
        let blk = slice(bf(DF_BLOCK, DF_HIDDEN))?;
        let ing_desc = slice((DF_LAYERS * 8 + DF_LAYERS * 9 + 2) * 8)?;
        let draft_vocab_ids = slice(DRAFT_VOCAB_MAX_LISTED * 4)?;
        let ing_pos = slice(INGEST_PREFILL_MAX_T * 2 * 4)?;
        let ing_slot = ing_pos + (INGEST_PREFILL_MAX_T * 4) as u64;
        let attn_part_o = slice(4 * DF_BLOCK * DF_N_Q * DF_HEAD * 4)?;
        let attn_part_ml = slice(4 * DF_BLOCK * DF_N_Q * 2 * 4)?;
        Ok(Self {
            x,
            h,
            c,
            q,
            k,
            v,
            attn,
            o,
            gu,
            ffn,
            qi8,
            qs,
            ai8,
            as_,
            fi8,
            fs,
            win_k,
            win_v,
            cos,
            sin,
            pos,
            slot,
            pmax,
            pid,
            fmax,
            fid,
            coef,
            hp,
            cand_val,
            cand_id,
            part_val,
            part_id,
            sel_out,
            stage_val,
            stage_id,
            meta,
            blk,
            ing_desc,
            draft_vocab_ids,
            ing_pos,
            ing_slot,
            attn_part_o,
            attn_part_ml,
        })
    }
}

/// Wave 39A — staging planes for ONE batched C-sequence draft. Carved once
/// by the caller and attached to the first runner via
/// [`Dflash2Runner::set_batch_scratch`]; the batched head, merge, rerank,
/// hidden-projection and selector all read/write these planes, so the whole
/// C-sequence draft costs ONE draft-head weight pass and ONE D2H + sync.
#[derive(Clone, Copy, Debug)]
pub struct Dflash2BatchScratch {
    /// Gathered mask rows [C * 7, DF_HIDDEN] bf16 (112 KiB at C = 4).
    pub sel_h: u64,
    /// Batched draft-head partials [C * 7, DF_N_TOPK_CHUNKS * DF_TOPK_PW].
    pub part_val: u64,
    pub part_id: u64,
    /// Merged / reranked candidate rows [C * 7, max(DF_RERANK_R, DF_SEL_K)].
    pub cand_val: u64,
    pub cand_id: u64,
    /// Wave 61B — two-stage merge window lists [C * 7, G * DF_RERANK_R]
    /// (G = 8 windows; the batched draft folds per-row window lists before
    /// the final rank-select stage, same shape as the C=1 route).
    pub stage_val: u64,
    pub stage_id: u64,
    /// hidden_projection rows [C * 7, DF_SEL_RANK] bf16.
    pub hp: u64,
    /// Walked draft ids [C * 7] i32.
    pub sel_out: u64,
    /// Per-sequence anchor tokens [C] i32 (uploaded once per draft).
    pub anchors: u64,
    /// Wave 40B — contiguous [C * 8, ...] trunk staging planes so the
    /// batched GEMMs read every weight matrix ONCE for all sequences
    /// (sizes at C = 4: x/h/c/q/attn/o 512 KiB each, gu 6.3 MiB, ffn 3.2
    /// MiB, fi8 3 MiB, qi8/ai8 512 KiB each, coef 128 KiB, scales < 20 KiB).
    pub bx: u64,
    pub hx: u64,
    pub cx: u64,
    pub qx: u64,
    pub kx: u64,
    pub vx: u64,
    pub attnx: u64,
    pub ox: u64,
    pub gux: u64,
    pub ffnx: u64,
    pub qi8x: u64,
    pub qsx: u64,
    pub ai8x: u64,
    pub asx: u64,
    pub fi8x: u64,
    pub fsx: u64,
    pub coefx: u64,
    /// Wave 51B — batched context-ingest planes: compacted tap rows
    /// [C * DF_BLOCK, DF_K_FC] bf16, its quantized form + scales, and the
    /// combined per-seq pos/slot staging [C, DF_BLOCK] x2 u32.
    pub ing_taps: u64,
    pub ing_qi8: u64,
    pub ing_qs: u64,
    pub ing_ps: u64,
    /// Wave 54B — packed cross-layer attn weight planes: the five layers'
    /// `attn_k` (and `attn_v`) affine planes concatenated along `out_dim`
    /// into one [DF_LAYERS * DF_N_KV * DF_HEAD, DF_HIDDEN] plane, so the
    /// batched ingest runs ONE `attn_k` GEMM + ONE `attn_v` GEMM instead of
    /// 2 * DF_LAYERS serial ones (bit-exact: each output cell depends only
    /// on its own weight row). Packed once by the ingest entry.
    pub ing_kc: u64,
    pub ing_ks: u64,
    pub ing_vc: u64,
    pub ing_vs: u64,
    /// Wave 54B — packed GEMM outputs [DF_MAX_BATCH_SEQS * DF_BLOCK rows,
    /// DF_LAYERS * DF_N_KV * DF_HEAD cols] bf16; layer l's slice for row r
    /// starts at r * DF_LAYERS * DF_N_KV * DF_HEAD + l * DF_N_KV * DF_HEAD.
    pub ing_kk: u64,
    pub ing_vv: u64,
}

impl Dflash2BatchScratch {
    /// Carve the batch planes off `planner` (aligned, frozen by the caller).
    pub fn carve(base: u64, planner: &mut VramArenaPlanner) -> Result<Self, RuntimeError> {
        let mut slice = |bytes: usize| -> Result<u64, RuntimeError> {
            Ok(base + planner.carve_bytes(bytes, 256)?.byte_offset as u64)
        };
        let sel_h = slice(DF_BATCH_ROWS * DF_HIDDEN * 2)?;
        let part_val = slice(DF_BATCH_ROWS * DF_N_TOPK_CHUNKS * (DF_TOPK_PW + 1) * 4)?;
        let part_id = slice(DF_BATCH_ROWS * DF_N_TOPK_CHUNKS * DF_TOPK_PW * 4)?;
        let cand_w = DF_RERANK_R.max(DF_SEL_K);
        let cand_val = slice(DF_BATCH_ROWS * cand_w * 4)?;
        let cand_id = slice(DF_BATCH_ROWS * cand_w * 4)?;
        // Wave 61B: two-stage merge window lists [rows, DF_MERGE_TS_G * cand_w].
        let stage_val = slice(DF_BATCH_ROWS * DF_MERGE_TS_G * cand_w * 4)?;
        let stage_id = slice(DF_BATCH_ROWS * DF_MERGE_TS_G * cand_w * 4)?;
        let hp = slice(DF_BATCH_ROWS * DF_SEL_RANK * 2)?;
        let sel_out = slice(DF_BATCH_ROWS * 4)?;
        let anchors = slice(DF_MAX_BATCH_SEQS * 4)?;
        // Wave 40B: contiguous [C * 8, ...] trunk staging planes (see the
        // struct doc for sizes).
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let bx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_HIDDEN))?;
        let hx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_HIDDEN))?;
        let cx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_HIDDEN))?;
        let qx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_N_Q * DF_HEAD))?;
        let kx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_N_KV * DF_HEAD))?;
        let vx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_N_KV * DF_HEAD))?;
        let attnx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_N_Q * DF_HEAD))?;
        let ox = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_HIDDEN))?;
        let gux = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, 2 * DF_N_FF))?;
        let ffnx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_N_FF))?;
        let qi8x = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * DF_HIDDEN)?;
        let qsx = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * (DF_HIDDEN / 128) * 4)?;
        let ai8x = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * DF_HIDDEN)?;
        let asx = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * (DF_HIDDEN / 128) * 4)?;
        let fi8x = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * DF_N_FF)?;
        let fsx = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * (DF_N_FF / 128) * 4)?;
        let coefx = slice(bf(DF_MAX_BATCH_SEQS * DF_BLOCK, DF_CONV_COEF))?;
        // Wave 51B: batched context-ingest planes (~1 MiB total).
        let ing_taps = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * DF_K_FC * 2)?;
        let ing_qi8 = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * DF_K_FC)?;
        let ing_qs = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * (DF_K_FC / 128) * 4)?;
        let ing_ps = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * 2 * 4)?;
        // Wave 54B: packed cross-layer attn weight planes (i8 codes +
        // bf16 scales, ~5.1 MiB) + the packed GEMM outputs (~320 KiB).
        let pk_rows = DF_LAYERS * DF_N_KV * DF_HEAD;
        let ing_kc = slice(pk_rows * DF_HIDDEN)?;
        let ing_ks = slice(pk_rows * (DF_HIDDEN / 128) * 2)?;
        let ing_vc = slice(pk_rows * DF_HIDDEN)?;
        let ing_vs = slice(pk_rows * (DF_HIDDEN / 128) * 2)?;
        let ing_kk = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * pk_rows * 2)?;
        let ing_vv = slice(DF_MAX_BATCH_SEQS * DF_BLOCK * pk_rows * 2)?;
        Ok(Self {
            sel_h, part_val, part_id, cand_val, cand_id, stage_val, stage_id,
            hp, sel_out, anchors,
            bx, hx, cx, qx, kx, vx, attnx, ox, gux, ffnx,
            qi8x, qsx, ai8x, asx, fi8x, fsx, coefx,
            ing_taps, ing_qi8, ing_qs, ing_ps,
            ing_kc, ing_ks, ing_vc, ing_vs, ing_kk, ing_vv,
        })
    }
}

/// The ten gated kernels the runner launches.
#[derive(Clone, Copy)]
pub struct Dflash2KernelTable<'k> {
    pub rmsnorm: &'k HipFunction,
    pub qknorm_rope: &'k HipFunction,
    pub cross_self_attn: &'k HipFunction,
    pub swiglu: &'k HipFunction,
    pub draft_head: &'k HipFunction,
    /// Wave 28B batched draft head: one weight-table pass for all mask rows.
    pub draft_head_batched: &'k HipFunction,
    /// Wave 28B: 4-rows-per-wave batched draft head (x staged in registers
    /// shared across 4 vocab rows; the fastest measured variant).
    pub draft_head_r4: &'k HipFunction,
    /// Wave 28B: GPU fold of draft-head partial argmax arrays.
    pub partial_fold: &'k HipFunction,
    /// Wave 28B: fused rmsnorm + fwht128-i8 quant (DF_HIDDEN sites).
    pub rmsnorm_quant: &'k HipFunction,
    /// Wave 28B: fused swiglu + fwht128-i8 quant (FFN sites).
    pub swiglu_quant: &'k HipFunction,
    pub fwht_quant: &'k HipFunction,
    pub affine_gemm: &'k HipFunction,
    /// Wave 28B: batched-T affine GEMM (one weight pass for all 8 block
    /// tokens; used for attn_k/attn_v/gate_up/down in the query pass).
    pub affine_gemm_t8: &'k HipFunction,
    pub copy_bf16: &'k HipFunction,
    pub add_bf16: &'k HipFunction,
    /// Wave 33B: plain bf16 GEMM for the conv coefficient projections and
    /// the selector's hidden_projection.
    pub bf16_gemm: &'k HipFunction,
    /// Wave 33B: the standalone dflash_conv (prepare or finish half).
    pub conv: &'k HipFunction,
    /// Wave 33B: batched draft head emitting per-chunk top-16 partials.
    pub draft_head_topk: &'k HipFunction,
    /// Wave 33B: global top-K merge (row_topk's rule), K = 16 or 32.
    pub topk_merge: &'k HipFunction,
    pub topk_rank: &'k HipFunction,
    /// Wave 33B: the greedy candidate-selector walk.
    pub select: &'k HipFunction,
    /// Wave 35B: DraftHeadQ2 logit_rerank_i8 candidate rescoring against
    /// output.weight (re-sorts the coarse top-32, keeps the top-16).
    pub rerank: &'k HipFunction,
    /// Wave 39A: batched-C draft head — TWO weight-table passes for all
    /// C * 7 mask rows in one launch (grid = chunks x 14-row halves).
    /// C * 7 mask rows (bit-identical per row to draft_head_topk).
    pub draft_head_topk_batch: &'k HipFunction,
    /// Wave 39A: batched-C selector walk (one block per sequence).
    pub select_seqs: &'k HipFunction,
    /// Wave 40B: batched bf16 GEMM with the t_chunks weight-pass loop (one
    /// weight pass for C * 8 rows; bit-identical per row to bf16_gemm).
    pub bf16_gemm_t32: &'k HipFunction,
    /// Wave 46A: the EXACT INT8 WMMA trunk twin (Wave 45B), the production
    /// default trunk for batch drafts with C >= 2 (see
    /// [`Dflash2Runner::set_wmma_trunk`] for the A/B override).
    pub w45_wmma: &'k HipFunction,
    /// Wave 75A: listed-vocab draft head (single-tile 1..=8 rows).
    pub draft_head_topk_listed: &'k HipFunction,
    /// Wave 75A: batched-C listed-vocab draft head (dual-tile 1..=32 rows).
    pub draft_head_topk_batch_listed: &'k HipFunction,
}

/// Zero-alloc steady-state DFlash2 block drafter over the gfx1201 kernels.
pub struct Dflash2Runner<'k> {
    rt: Arc<HipRuntime>,
    stream: *mut c_void,
    k: Dflash2KernelTable<'k>,
    b: Dflash2Bindings,
    s: Dflash2Scratch,
    /// Wave 39A: batch-draft staging (attached to ONE runner per batch;
    /// `draft_7_tokens_batch_with_anchors` reads it off `runners[0]`).
    batch: Option<Dflash2BatchScratch>,
    /// Wave 40B: when set, the draft entry points synchronize between
    /// stages and record per-stage milliseconds in `stage_ms` (probe mode
    /// for the e2e bench; the syncs serialize the stream, so timings in
    /// probe mode read slightly high).
    probe: bool,
    /// Wave 40B per-stage ms: [trunk, draft_head, topk_merge, rerank,
    /// hidden_proj+select, d2h].
    pub stage_ms: [f64; 6],
    /// Wave 42B: hipGraph tapes of the draft launch sequences.
    /// Wave 44B: the block-emb pointer moved OUT of the capture (fixed
    /// `s.blk` staging), so every pointer frozen in a tape is runner-fixed.
    /// The tapes are therefore per-entry-point singletons keyed by
    /// (mode, c) — `rerank_on` is fixed by the bindings — and steady-state
    /// decode captures AT MOST ONCE per slot (on its second call).
    /// `FERRITE_NO_DRAFT_GRAPH=1` keeps the uncaptured reference path.
    graphs_greedy: DraftGraphSlot,
    graphs_anchor: DraftGraphSlot,
    graphs_batch: [DraftGraphSlot; DF_MAX_BATCH_SEQS + 1],
    /// Wave 54B: hipGraph tapes of the batched context-ingest launch burst
    /// (the `ingest_tape_batched` sequence). Keyed by the EXACT geometry
    /// frozen in the tape: (taps_base, per-seq n_ctxs, c) — every kernel
    /// grid, copy size and GEMM routing in the burst depends only on that
    /// tuple; positions/slots ride the fixed `bs.ing_ps` plane staged by
    /// the entry OUTSIDE the capture (pinned H2D). Deferred capture on the
    /// second call per key, like the draft tapes. `FERRITE_NO_INGEST_GRAPH=1`
    /// keeps the uncaptured eager path for the A/B.
    graphs_ingest: HashMap<(u64, [u32; 4], usize), DraftGraphSlot>,
    /// Wave 55B: hipGraph tapes of the C=1 context-ingest launch burst
    /// (the `ingest_tape_c1` sequence). Keyed by (taps_dev, n_ctx) — every
    /// grid in the burst depends only on n_ctx; positions/slots ride the
    /// fixed `s.pos` plane staged by the entry OUTSIDE the capture. Same
    /// deferred-capture contract as the batched tape; `FERRITE_NO_INGEST_GRAPH=1`
    /// keeps the eager path for the A/B.
    graphs_ingest_c1: HashMap<(u64, usize), DraftGraphSlot>,
    /// Workstream 1: hipGraph tapes of steps 1..4 of C=1 context ingest
    /// (`quant -> fc -> normquant -> 5-layer K/V GEMM into s.gu`), keyed by
    /// `(taps_dev, n_rows)` so `ingest_fc_kv_async` runs on an aux stream and
    /// `commit_ingested_kv` commits `0..n_commit` via `qknorm_rope`.
    graphs_ingest_fc_kv: HashMap<(u64, usize), DraftGraphSlot>,
    /// Wave 54B: pinned staging for the combined pos/slot H2D (a pageable
    /// H2D behaves as an implicit stream wait in the ROCm runtime; Wave 47B
    /// pinned the draft anchor rows, this pins the ingest ps plane).
    ing_ps_pin: Option<PinnedHost>,
    /// Wave 84: rotating slot index into `ing_ps_pin` so back-to-back async
    /// H2D copies during wide prefill never overwrite an in-flight slot.
    ing_pin_slot: usize,
    /// Wave 57B: pinned staging for the per-step DRAFT-window traffic: the
    /// block pos/slot H2D, the meta H2D, the batch anchors H2D and the
    /// drafted-id readback. Every one of these was a pageable copy before:
    /// pageable copies behave as implicit stream waits in the ROCm runtime
    /// (Wave 47B/54B lesson), so each one serialized the host against the
    /// previous step's restore/ingest backlog inside the draft window.
    /// Slots are written once per draft call and every draft call ends in a
    /// `stream_synchronize`, so a slot is never overwritten while its copy
    /// is still pending. (The eager `run_block -> head_selected` path
    /// re-stages META with the same ctx_len — the only field the block-pass
    /// kernels read — so that re-stage is benign even if it races.)
    draft_pin: Option<PinnedHost>,
    /// Wave 54B: the packed cross-layer attn weight planes have been filled
    /// once after the batch scratch was attached (see `pack_attn_weights`).
    ing_pack_done: bool,
    /// Wave 44B: total hipGraph captures this runner has performed (the
    /// e2e bench asserts zero recaptures across consecutive draft steps).
    graph_captures: usize,
    /// Wave 55B: captures of the INGEST tapes (batched + C=1) counted
    /// separately so the draft-tape recapture invariants above stay exact.
    ingest_captures: usize,
    /// Wave 45B: probe-only EXACT INT8 WMMA trunk twin
    /// (`ferrite_w45_dflash_i8_wmma`, resolved by the e2e bench from the drafter
    /// bundle; production ferrited never sets it, so it stays on the scalar
    /// path). `wmma_mask` routes trunk GEMM sites through it: bit0 q,
    /// bit1 kv, bit2 o_proj, bit3 gate_up, bit4 down; Wave 55B per-site
    /// 2-bit geometry field at bits 8+2*site: 0 = 8 waves (128 rows/block),
    /// 1 = 4 waves (64), 2 = 2 waves (32), 3 = 1 wave (16 rows/block).
    /// All geometries are bit-identical (per-wave math is geometry-free).
    wmma_fn: Option<&'k HipFunction>,
    wmma_mask: u32,
    /// Wave 52B: probe-only BF16 WMMA draft head twin
    /// (`ferrite_w52_head_wmma`, resolved by the e2e bench from the drafter
    /// bundle; production never sets it until promotion). When set, BOTH
    /// head launch sites (C=1 `head_launches` and the batched Stage B)
    /// route the top-k head through it instead of the scalar kernels.
    head_wmma: Option<&'k HipFunction>,
    /// Wave 46A: production default routing. Armed at construction; the
    /// FIRST `draft_7_tokens_batch_with_anchors` call (c >= 2) fires it —
    /// routing the batch trunk through `k.w45_wmma` at `W45_BATCH_MASK`
    /// before the draft tapes capture — and disarms. Any explicit
    /// [`Self::set_wmma_trunk`] call disarms it too, so A/B probes keep
    /// exact scalar/WMMA control. C = 1 drafts never fire it (they
    /// delegate to `draft_7_tokens_with_anchor` before this point).
    wmma_auto: bool,
    /// Wave 70C: auxiliary streams & disable-timing events for multi-stream
    /// `hipGraph` fork/join inside C=1 `ingest_tape_c1` and `draft_tape`.
    /// Lazily initialized outside graph capture when `rt.has_event_ops()`.
    aux_streams: Vec<HipStreamGuard>,
    aux_events: Vec<HipEventGuard>,
    df_fork_join: bool,
    /// Wave 75A / Wave 91: reduced 24K base + 4K dynamic context draft vocabulary
    /// gated behind `FERRITE_DF_DRAFT_VOCAB=1` (or [`Self::set_draft_vocab`]).
    use_draft_vocab: bool,
    draft_vocab: Option<DraftVocab>,
    vocab_pin: Option<PinnedHost>,
    /// Wave 87: optional GQA-8 shared-KV cross+self attention kernel
    /// (`ferrite_w87_dflash_cross_self_attn_gqa8_h128`), resolved from the
    /// `ferrite_dflash2_drafter` bundle when registered; falls back cleanly to
    /// `k.cross_self_attn` otherwise. Controlled by `FERRITE_DF_GQA8` (default ON).
    gqa8_kernels: Option<LoadedKernelTable>,
    use_gqa8_attn: bool,
    /// Wave 89: split-KV GQA-8 attention (`FERRITE_DF_SPLITKV != "0"`, default ON).
    df_splitkv: bool,
    /// Wave 89: WMMA BF16 GEMM for `out_dim == 512` conv projections
    /// (`FERRITE_DF_CONV_WMMA != "0"`, default ON).
    df_conv_wmma: bool,
    /// Wave 90: fused DFlash2 conv kernels (`FERRITE_W90_DF_CONV != "0"`, default ON
    /// when resolved from the `ferrite_dflash2_drafter` bundle).
    df_w90_conv: bool,
    /// Wave 89: lazily allocated 10 MiB pinned host buffer for
    /// `save_kv_window` / `restore_kv_window`.
    kv_win_pin: RefCell<Option<PinnedHost>>,
    /// Wave 88: in-flight async draft state set by
    /// `launch_draft_7_tokens_with_anchor_async` and consumed by
    /// `finish_draft_7_tokens`.
    pending_draft: Option<PendingDraft>,
    ctx_len: usize,
    kv_cursor: usize,
}

/// Wave 89: snapshot of the DFlash2 sliding KV window across all 5 layers
/// (`[0..ctx_len]` prefix of `win_k` and `win_v` in layer-major order).
#[derive(Clone, Debug)]
pub struct DflashKvWindow {
    pub win_k: Vec<u16>,
    pub win_v: Vec<u16>,
    pub ctx_len: usize,
    pub kv_cursor: usize,
}

/// Wave 88: tracks an in-flight async anchored draft between launch and finish.
struct PendingDraft {
    is_graphed: bool,
    t0: Option<Instant>,
}

/// Wave 44B: one per-entry-point hipGraph slot — deferred-capture counter
/// plus the instantiated exec (captured on the SECOND call, replayed after).
#[derive(Default)]
struct DraftGraphSlot {
    seen: u32,
    graph: Option<HipGraphExecGuard>,
}

/// What a draft entry point must do for this call: run the tape eagerly
/// (first call), capture it now (second call), or replay the captured graph.
enum SlotStep {
    Eager,
    Capture,
    Replay,
}

impl DraftGraphSlot {
    fn step(&mut self) -> SlotStep {
        self.seen += 1;
        if self.graph.is_some() {
            SlotStep::Replay
        } else if self.seen >= 2 {
            SlotStep::Capture
        } else {
            SlotStep::Eager
        }
    }

    fn replay(&self, stream: *mut c_void) -> Result<(), RuntimeError> {
        Ok(self
            .graph
            .as_ref()
            .expect("replay after capture")
            .launch_raw(stream)?)
    }
}

impl<'k> Dflash2Runner<'k> {
    /// Build the runner and upload the precomputed NeoX RoPE cos/sin table
    /// (theta 1e7, head_dim 128, 64 frequency pairs).
    pub fn new(
        rt: Arc<HipRuntime>,
        stream: *mut c_void,
        k: Dflash2KernelTable<'k>,
        b: Dflash2Bindings,
        s: Dflash2Scratch,
    ) -> Result<Self, RuntimeError> {
        let use_gqa8_attn = DF_N_Q == 16
            && DF_N_KV == 2
            && DF_HEAD == 128
            && std::env::var_os("FERRITE_DF_GQA8")
                .map(|v| v != "0")
                .unwrap_or(true);
        let df_w90_conv = std::env::var_os("FERRITE_W90_DF_CONV")
            .map(|v| v != "0")
            .unwrap_or(true);
        let gqa8_kernels = if use_gqa8_attn || df_w90_conv {
            ferrite_kernels::GFX1201_BUNDLES
                .iter()
                .find(|spec| spec.bundle_name == "ferrite_dflash2_drafter")
                .and_then(|spec| spec.hsaco_path.map(|p| (p, spec.expected_kernels)))
                .and_then(|(p, exp)| LoadedKernelTable::load_from_paths(&rt, &[(p, exp)]).ok())
        } else {
            None
        };
        let runner = Self {
            rt,
            stream,
            k,
            b,
            s,
            batch: None,
            probe: false,
            stage_ms: [0.0; 6],
            graphs_greedy: DraftGraphSlot::default(),
            graphs_anchor: DraftGraphSlot::default(),
            graphs_batch: std::array::from_fn(|_| DraftGraphSlot::default()),
            graphs_ingest: HashMap::new(),
            graphs_ingest_c1: HashMap::new(),
            graphs_ingest_fc_kv: HashMap::new(),
            ing_ps_pin: None,
            ing_pin_slot: 0,
            draft_pin: None,
            ing_pack_done: false,
            graph_captures: 0,
            ingest_captures: 0,
            wmma_fn: None,
            head_wmma: None,
            wmma_mask: 0,
            wmma_auto: true,
            aux_streams: Vec::new(),
            aux_events: Vec::new(),
            df_fork_join: std::env::var_os("FERRITE_DF_FORK_JOIN")
                .map(|v| v == "1")
                .unwrap_or(false),
            use_draft_vocab: std::env::var_os("FERRITE_DF_DRAFT_VOCAB")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            draft_vocab: None,
            vocab_pin: None,
            gqa8_kernels,
            use_gqa8_attn,
            df_splitkv: std::env::var_os("FERRITE_DF_SPLITKV")
                .map(|v| v != "0")
                .unwrap_or(true),
            df_conv_wmma: std::env::var_os("FERRITE_DF_CONV_WMMA")
                .map(|v| v != "0")
                .unwrap_or(true),
            df_w90_conv,
            kv_win_pin: RefCell::new(None),
            pending_draft: None,
            ctx_len: 0,
            kv_cursor: 0,
        };
        let mut cos = vec![0.0f32; DF_ROPE_POS * 64];
        let mut sin = vec![0.0f32; DF_ROPE_POS * 64];
        for p in 0..DF_ROPE_POS {
            for i in 0..64 {
                let freq = 1.0f32 / DF_ROPE_THETA.powf((2 * i) as f32 / DF_HEAD as f32);
                cos[p * 64 + i] = (p as f32 * freq).cos();
                sin[p * 64 + i] = (p as f32 * freq).sin();
            }
        }
        runner.h2d(runner.s.cos, bytes_of(&cos))?;
        runner.h2d(runner.s.sin, bytes_of(&sin))?;
        let dk = DF_N_KV * DF_HEAD;
        let kv_slice_bytes = (DF_BLOCK * dk * 2) as u64;
        let mut desc = [0u64; DF_LAYERS * 8 + DF_LAYERS * 9 + 2];
        for l in 0..DF_LAYERS {
            let lay = &runner.b.layers[l];
            let base = l * 8;
            desc[base] = lay.attn_k.codes;
            desc[base + 1] = lay.attn_k.scales;
            desc[base + 2] = lay.attn_v.codes;
            desc[base + 3] = lay.attn_v.scales;
            desc[base + 4] = lay.attn_k_norm;
            desc[base + 5] = runner.s.win_k[l];
            desc[base + 6] = runner.s.win_v[l];
            desc[base + 7] = runner.s.gu + (l as u64) * 2 * kv_slice_bytes;
            let qbase = DF_LAYERS * 8 + l * 9;
            desc[qbase] = lay.attn_q.codes;
            desc[qbase + 1] = lay.attn_q.scales;
            desc[qbase + 2] = lay.attn_k.codes;
            desc[qbase + 3] = lay.attn_k.scales;
            desc[qbase + 4] = lay.attn_v.codes;
            desc[qbase + 5] = lay.attn_v.scales;
            desc[qbase + 6] = runner.s.q;
            desc[qbase + 7] = runner.s.k;
            desc[qbase + 8] = runner.s.v;
        }
        desc[DF_LAYERS * 8 + DF_LAYERS * 9] = runner.s.ai8;
        desc[DF_LAYERS * 8 + DF_LAYERS * 9 + 1] = runner.s.as_;
        runner.h2d(runner.s.ing_desc, bytes_of(&desc))?;
        Ok(runner)
    }

    /// Live context rows currently held in the sliding window.
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Wave 44B: total hipGraph captures performed by this runner. Steady
    /// state at fixed (mode, c, rerank_on) captures each draft tape AT MOST
    /// ONCE (on its second call); the e2e bench asserts zero growth across
    /// consecutive draft steps with advancing pos/n_ctx.
    pub fn graph_captures(&self) -> usize {
        self.graph_captures
    }

    /// Wave 55B: total hipGraph captures of the INGEST tapes (batched +
    /// C=1), separate from the draft-tape counter (W54B/W55B capture-count
    /// gates read this).
    pub fn ingest_captures(&self) -> usize {
        self.ingest_captures
    }

    /// Wave 45B: route the trunk GEMM sites selected by `mask` through the
    /// probe-only EXACT INT8 WMMA twin `f` (see the `wmma_mask` field docs).
    /// Drops the captured draft tapes so the next drafts recapture with the
    /// new routing; `None` + `0` restores the pure scalar path.
    pub fn set_wmma_trunk(&mut self, f: Option<&'k HipFunction>, mask: u32) {
        self.wmma_fn = f;
        self.wmma_mask = mask;
        // Wave 46A: an explicit routing choice wins over the production
        // auto-default (this call disarms it).
        self.wmma_auto = false;
        self.graphs_greedy = DraftGraphSlot::default();
        self.graphs_anchor = DraftGraphSlot::default();
        self.graphs_batch = std::array::from_fn(|_| DraftGraphSlot::default());
        // Wave 54B: the ingest tape's fc GEMM routing depends on the mask.
        self.graphs_ingest.clear();
        // Wave 55B: the C=1 ingest tape embeds the same gemm seam.
        self.graphs_ingest_c1.clear();
    }

    /// Wave 52B: route BOTH head launch sites (C=1 `head_launches` and the
    /// batched Stage B head) through the probe-only BF16 WMMA head twin `f`
    /// (bench A/B seam; drops the captured draft tapes like `set_wmma_trunk`).
    pub fn set_head_wmma(&mut self, f: Option<&'k HipFunction>) {
        self.head_wmma = f;
        self.graphs_greedy = DraftGraphSlot::default();
        self.graphs_anchor = DraftGraphSlot::default();
        self.graphs_batch = std::array::from_fn(|_| DraftGraphSlot::default());
    }

    /// Wave 75A / Wave 91: enable or disable the reduced 24K + 4K dynamic context draft
    /// vocabulary (`FERRITE_DF_DRAFT_VOCAB=1` sets this at construction). Drops the
    /// captured draft tapes when toggled so the next drafts recapture cleanly.
    pub fn set_draft_vocab(&mut self, on: bool) {
        if self.use_draft_vocab != on {
            self.use_draft_vocab = on;
            self.graphs_anchor = DraftGraphSlot::default();
            self.graphs_batch = std::array::from_fn(|_| DraftGraphSlot::default());
        }
    }

    /// Whether the reduced listed draft vocabulary is currently active.
    pub fn draft_vocab_enabled(&self) -> bool {
        self.use_draft_vocab
    }

    /// Note prompt tokens into the dynamic context ring (latest 3072 distinct
    /// non-base tokens). No-op when reduced draft vocabulary is disabled.
    pub fn note_prompt_tokens(&mut self, tokens: &[u32]) {
        if !self.use_draft_vocab {
            return;
        }
        let dv = self
            .draft_vocab
            .get_or_insert_with(|| DraftVocab::qwen4_default(QWEN4_VOCAB_SIZE));
        dv.note_prompt_u32(tokens);
    }

    /// Note a single token (anchor, accepted draft, or missed target pick)
    /// into the dynamic context ring. No-op when reduced draft vocabulary is disabled.
    pub fn note_context_token(&mut self, token: u32) {
        if !self.use_draft_vocab {
            return;
        }
        let dv = self
            .draft_vocab
            .get_or_insert_with(|| DraftVocab::qwen4_default(QWEN4_VOCAB_SIZE));
        dv.note_u32(token);
    }

    /// Note a slice of committed/accepted tokens into the dynamic context ring.
    pub fn note_context_tokens(&mut self, tokens: &[u32]) {
        if !self.use_draft_vocab {
            return;
        }
        let dv = self
            .draft_vocab
            .get_or_insert_with(|| DraftVocab::qwen4_default(QWEN4_VOCAB_SIZE));
        dv.note_slice_u32(tokens);
    }

    /// Summary of the active listed draft vocabulary: `(base_len, ctx_cap, n_listed, ctx_noted)`.
    pub fn draft_vocab_info(&mut self) -> Option<(usize, usize, usize, u64)> {
        if !self.use_draft_vocab {
            return None;
        }
        let dv = self
            .draft_vocab
            .get_or_insert_with(|| DraftVocab::qwen4_default(QWEN4_VOCAB_SIZE));
        Some((dv.base_len(), dv.ctx().cap(), dv.n_listed(), dv.ctx().noted_count()))
    }

    /// Wave 75A: stage dirty `DraftVocab` / `DraftCtx` rows into pinned host
    /// memory and queue async H2D copy(s) onto `self.stream` into
    /// `self.s.draft_vocab_ids` OUTSIDE any hipGraph capture.
    fn stage_draft_vocab(&mut self) -> Result<(), RuntimeError> {
        if !self.use_draft_vocab {
            return Ok(());
        }
        if self.vocab_pin.is_none() {
            self.vocab_pin = Some(PinnedHost::alloc(&self.rt, DRAFT_VOCAB_MAX_LISTED * 4)?);
        }
        let pin_ptr = self.vocab_pin.as_mut().expect("vocab_pin").as_mut_ptr() as *mut i32;
        let (upload, n_listed, ctx_off) = {
            let dv = self
                .draft_vocab
                .get_or_insert_with(|| DraftVocab::qwen4_default(QWEN4_VOCAB_SIZE));
            let upload = dv.take_dirty_upload();
            if upload.is_empty() {
                return Ok(());
            }
            let n_listed = dv.n_listed();
            if n_listed > DRAFT_VOCAB_MAX_LISTED {
                return Err(RuntimeError::Geometry(format!(
                    "draft_vocab n_listed {n_listed} > max {DRAFT_VOCAB_MAX_LISTED}"
                )));
            }
            let table = dv.table();
            let ctx_off = dv.ctx_offset();
            if upload.full_table {
                unsafe {
                    std::ptr::copy_nonoverlapping(table.as_ptr(), pin_ptr, n_listed);
                }
            } else if upload.full_ctx {
                let count = n_listed - ctx_off;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        table.as_ptr().add(ctx_off),
                        pin_ptr.add(ctx_off),
                        count,
                    );
                }
            } else {
                for &(ring_start, count) in &upload.spans[..upload.num_spans] {
                    if count == 0 {
                        continue;
                    }
                    let elem_off = ctx_off + ring_start;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            table.as_ptr().add(elem_off),
                            pin_ptr.add(elem_off),
                            count,
                        );
                    }
                }
            }
            (upload, n_listed, ctx_off)
        };
        let dev_base = self.s.draft_vocab_ids;
        if upload.full_table {
            let src = unsafe { std::slice::from_raw_parts(pin_ptr as *const u8, n_listed * 4) };
            self.h2d(dev_base, src)?;
        } else if upload.full_ctx {
            let count = n_listed - ctx_off;
            let src = unsafe {
                std::slice::from_raw_parts(pin_ptr.add(ctx_off) as *const u8, count * 4)
            };
            self.h2d(dev_base + (ctx_off * 4) as u64, src)?;
        } else {
            for &(ring_start, count) in &upload.spans[..upload.num_spans] {
                if count == 0 {
                    continue;
                }
                let elem_off = ctx_off + ring_start;
                let src = unsafe {
                    std::slice::from_raw_parts(pin_ptr.add(elem_off) as *const u8, count * 4)
                };
                self.h2d(dev_base + (elem_off * 4) as u64, src)?;
            }
        }
        Ok(())
    }

    /// Wave 46A: re-arm the production auto-default (test seam: restores a
    /// runner to the constructed state where the next batch draft with
    /// c >= 2 routes the trunk through `k.w45_wmma` at `W45_BATCH_MASK`).
    pub fn arm_wmma_auto(&mut self) {
        self.wmma_auto = true;
    }

    /// Wave 46A: disarm the production auto-default WITHOUT touching the
    /// routing or the captured hipGraph tapes (test seam for legs that must
    /// keep the pure scalar path they already captured; `set_wmma_trunk`
    /// also pins the routing but additionally drops the tapes).
    pub fn disarm_wmma_auto(&mut self) {
        self.wmma_auto = false;
    }

    /// Wave 46A: the live trunk routing — `Some(mask)` when the WMMA twin
    /// is routed, `None` on the pure scalar path (test/readback seam).
    pub fn wmma_routing(&self) -> Option<u32> {
        self.wmma_fn.map(|_| self.wmma_mask)
    }

    /// Wave 45B / Wave 84: launch `ferrite_w45_dflash_i8_wmma` with explicit wave
    /// count (`waves` in 1, 2, 4, 8 -> 16..=128 output rows per block).
    #[allow(clippy::too_many_arguments)]
    fn launch_w45_wmma(
        &self,
        f: &HipFunction,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        k: usize,
        out_dim: usize,
        res: u64,
        t_total: usize,
        split: Option<(&AffinePlane, u64, usize)>,
        waves: u32,
    ) -> Result<(), RuntimeError> {
        let rows_per_block = (waves as usize) * 16;
        let (w_b, ws_b, out_b, split_row) = match split {
            Some((wb, ob, sr)) => (wb.codes, wb.scales, ob, sr),
            None => (0u64, 0u64, 0u64, 0usize),
        };
        let mut a = KernelArgs::new();
        a.push(x)
            .push(xs)
            .push(w.codes)
            .push(w.scales)
            .push(out)
            .push(k as u32)
            .push(out_dim as u32)
            .push(res)
            .push(w_b)
            .push(ws_b)
            .push(out_b)
            .push(split_row as u32)
            .push(t_total as u32);
        launch_kernel(
            f,
            [
                ((out_dim + rows_per_block - 1) / rows_per_block) as u32,
                ((t_total + 15) / 16) as u32,
                1,
            ],
            [waves * 32, 1, 1],
            0,
            self.stream,
            &mut a,
        )?;
        Ok(())
    }

    /// Wave 45B: launch the WMMA trunk twin for `site` when routed; returns
    /// true when the launch happened (the caller then skips its scalar launch).
    /// `split` carries the K/V split-output fusion (v plane, v out, split row).
    /// All arguments are fixed device pointers or constants, so the launch is
    /// hipGraph-capture-safe like the scalar twin.
    #[allow(clippy::too_many_arguments)]
    fn gemm_wmma(
        &self,
        site: u32,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        k: usize,
        out_dim: usize,
        res: u64,
        t_total: usize,
        split: Option<(&AffinePlane, u64, usize)>,
    ) -> Result<bool, RuntimeError> {
        let Some(f) = self.wmma_fn else {
            return Ok(false);
        };
        if self.wmma_mask & (1u32 << site) == 0 {
            return Ok(false);
        }
        // Wave 55B: per-site 2-bit geometry field at bits 8+2*site:
        // 0 -> 8 waves (128 rows/block), 1 -> 4 waves (64 rows/block, the
        // old Wave 45B narrow bit), 2 -> 2 waves (32 rows/block), 3 -> 1
        // wave (16 rows/block). The kernel reads blockDim.x at runtime and
        // each wave owns its own 16-row tile with an identical group order,
        // so ALL geometries are BIT-identical — pure scheduling. Narrow
        // geometries exist to fill the 64-CU GPU at small out_dims: 8-wave
        // grids are 16 WGs at out=2048 / 8 WGs at out=1024 (C=1 grid.y=1),
        // starving 48-56 CUs; 1-wave gives 128/64 WGs.
        let geo = (self.wmma_mask >> (8 + 2 * site)) & 3;
        let waves: u32 = 8u32 >> geo;
        self.launch_w45_wmma(f, x, xs, w, out, k, out_dim, res, t_total, split, waves)?;
        Ok(true)
    }

    /// Wave 44B: reset the drafter's sliding-window bookkeeping for a fresh
    /// generation (the `--warmup-runs` seam). Zeroes the live context length
    /// and write cursor; the window planes are overwritten by the next
    /// `ingest_context_taps` from row 0. The captured hipGraph tapes stay
    /// instantiated (that is the point of warm-up).
    pub fn reset_window_state(&mut self) {
        self.ctx_len = 0;
        self.kv_cursor = 0;
        self.pending_draft = None;
        if let Some(dv) = self.draft_vocab.as_mut() {
            dv.reset_ctx();
        }
    }

    /// Physical start slot in `[0..DF_WINDOW)` of the oldest live context row
    /// inside the circular `win_k` / `win_v` ring.
    pub fn ring_start(&self) -> usize {
        if self.ctx_len == 0 {
            0
        } else {
            (self.kv_cursor + DF_WINDOW - self.ctx_len) % DF_WINDOW
        }
    }

    /// Wave 89: lazily allocate the 10 MiB pinned host staging buffer for
    /// [`Self::save_kv_window`] and [`Self::restore_kv_window`].
    fn ensure_kv_win_pin(&self) -> Result<std::cell::RefMut<'_, Option<PinnedHost>>, RuntimeError> {
        let mut guard = self.kv_win_pin.borrow_mut();
        if guard.is_none() {
            let bytes = 2 * DF_LAYERS * DF_WINDOW * DF_N_KV * DF_HEAD * 2;
            *guard = Some(PinnedHost::alloc(&self.rt, bytes)?);
        }
        Ok(guard)
    }

    /// Wave 89: snapshot the live `ctx_len` rows of `win_k` and `win_v`
    /// across all 5 layers (linearizing a wrapped circular ring into logical
    /// order `[0..ctx_len)`) via pinned host staging on `self.stream`.
    pub fn save_kv_window(&self) -> Result<DflashKvWindow, RuntimeError> {
        if self.ctx_len > DF_WINDOW || self.kv_cursor > DF_WINDOW {
            return Err(RuntimeError::Geometry(format!(
                "save_kv_window: invalid state ctx_len={} kv_cursor={} > DF_WINDOW={DF_WINDOW}",
                self.ctx_len, self.kv_cursor
            )));
        }
        if self.ctx_len == 0 {
            return Ok(DflashKvWindow {
                win_k: Vec::new(),
                win_v: Vec::new(),
                ctx_len: 0,
                kv_cursor: 0,
            });
        }
        let row_elems = DF_N_KV * DF_HEAD;
        let row_bytes = row_elems * 2;
        let layer_elems = self.ctx_len * row_elems;
        let layer_bytes = layer_elems * 2;
        let total_elems = DF_LAYERS * layer_elems;
        let total_bytes = total_elems * 2;
        let start = self.ring_start();
        let n1 = (DF_WINDOW - start).min(self.ctx_len);
        let n2 = self.ctx_len - n1;
        let b1 = n1 * row_bytes;
        let b2 = n2 * row_bytes;
        let mut guard = self.ensure_kv_win_pin()?;
        let base = guard
            .as_mut()
            .ok_or_else(|| RuntimeError::Bindings("kv_win pinned staging".into()))?
            .as_mut_ptr() as *mut u8;
        for l in 0..DF_LAYERS {
            let k_off = l * layer_bytes;
            let v_off = total_bytes + l * layer_bytes;
            self.rt.memcpy_dtoh_async(
                unsafe { base.add(k_off) as *mut c_void },
                (self.s.win_k[l] + (start * row_bytes) as u64) as *const c_void,
                b1,
                self.stream,
            )?;
            self.rt.memcpy_dtoh_async(
                unsafe { base.add(v_off) as *mut c_void },
                (self.s.win_v[l] + (start * row_bytes) as u64) as *const c_void,
                b1,
                self.stream,
            )?;
            if b2 > 0 {
                self.rt.memcpy_dtoh_async(
                    unsafe { base.add(k_off + b1) as *mut c_void },
                    self.s.win_k[l] as *const c_void,
                    b2,
                    self.stream,
                )?;
                self.rt.memcpy_dtoh_async(
                    unsafe { base.add(v_off + b1) as *mut c_void },
                    self.s.win_v[l] as *const c_void,
                    b2,
                    self.stream,
                )?;
            }
        }
        self.rt.stream_synchronize(self.stream)?;
        let mut win_k = vec![0u16; total_elems];
        let mut win_v = vec![0u16; total_elems];
        unsafe {
            std::ptr::copy_nonoverlapping(base as *const u16, win_k.as_mut_ptr(), total_elems);
            std::ptr::copy_nonoverlapping(
                base.add(total_bytes) as *const u16,
                win_v.as_mut_ptr(),
                total_elems,
            );
        }
        Ok(DflashKvWindow {
            win_k,
            win_v,
            ctx_len: self.ctx_len,
            kv_cursor: self.ctx_len % DF_WINDOW,
        })
    }

    /// Wave 89: restore a previously saved (linearized) [`DflashKvWindow`] back
    /// into slots `[0..win.ctx_len)` of `win_k` and `win_v` via pinned host
    /// staging on `self.stream`.
    pub fn restore_kv_window(&mut self, win: &DflashKvWindow) -> Result<(), RuntimeError> {
        if win.ctx_len > DF_WINDOW || win.kv_cursor > DF_WINDOW {
            return Err(RuntimeError::Geometry(format!(
                "restore_kv_window: invalid snapshot ctx_len={} kv_cursor={} > DF_WINDOW={DF_WINDOW}",
                win.ctx_len, win.kv_cursor
            )));
        }
        let row_elems = DF_N_KV * DF_HEAD;
        let layer_elems = win.ctx_len * row_elems;
        let layer_bytes = layer_elems * 2;
        let total_elems = DF_LAYERS * layer_elems;
        let total_bytes = total_elems * 2;
        if win.win_k.len() != total_elems || win.win_v.len() != total_elems {
            return Err(RuntimeError::Geometry(format!(
                "restore_kv_window: expected {} u16s per plane for ctx_len={}, got win_k={} win_v={}",
                total_elems,
                win.ctx_len,
                win.win_k.len(),
                win.win_v.len()
            )));
        }
        self.reset_window_state();
        if win.ctx_len > 0 {
            let mut guard = self.ensure_kv_win_pin()?;
            let base = guard
                .as_mut()
                .ok_or_else(|| RuntimeError::Bindings("kv_win pinned staging".into()))?
                .as_mut_ptr() as *mut u8;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    win.win_k.as_ptr(),
                    base as *mut u16,
                    total_elems,
                );
                std::ptr::copy_nonoverlapping(
                    win.win_v.as_ptr(),
                    base.add(total_bytes) as *mut u16,
                    total_elems,
                );
            }
            for l in 0..DF_LAYERS {
                let k_off = l * layer_bytes;
                let v_off = total_bytes + l * layer_bytes;
                self.rt.memcpy_htod_async(
                    self.s.win_k[l] as *mut c_void,
                    unsafe { base.add(k_off) as *const c_void },
                    layer_bytes,
                    self.stream,
                )?;
                self.rt.memcpy_htod_async(
                    self.s.win_v[l] as *mut c_void,
                    unsafe { base.add(v_off) as *const c_void },
                    layer_bytes,
                    self.stream,
                )?;
            }
        }
        self.ctx_len = win.ctx_len;
        self.kv_cursor = win.ctx_len % DF_WINDOW;
        self.stage_meta(self.ctx_len as u32, 0)?;
        self.rt.stream_synchronize(self.stream)?;
        Ok(())
    }

    /// The runner's pre-carved scratch planes (readback / debug seam).
    pub fn scratch(&self) -> &Dflash2Scratch {
        &self.s
    }

    /// The runner's resolved device bindings (readback / debug seam).
    pub fn bindings(&self) -> &Dflash2Bindings {
        &self.b
    }

    /// Device -> host raw byte readback on the runner's stream (syncs).
    pub fn read_bytes(&self, dev: u64, out: &mut [u8]) -> Result<(), RuntimeError> {
        self.d2h(out, dev)?;
        self.rt.stream_synchronize(self.stream)?;
        Ok(())
    }

    /// Device -> host bf16 plane readback on the runner's stream (syncs).
    pub fn read_bf16(&self, dev: u64, out: &mut [u16]) -> Result<(), RuntimeError> {
        // Safety: u16 is a 2-byte POD with no padding.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) };
        self.d2h(bytes, dev)?;
        self.rt.stream_synchronize(self.stream)?;
        Ok(())
    }

    /// Window write cursor (next slot a block row lands in).
    pub fn kv_cursor(&self) -> usize {
        self.kv_cursor
    }

    fn launch(
        &self,
        f: &HipFunction,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut KernelArgs,
    ) -> Result<(), RuntimeError> {
        launch_kernel(f, grid, block, 0, self.stream, args)?;
        Ok(())
    }

    /// Wave 87: select the GQA-8 shared-KV cross+self attention kernel when
    /// registered and enabled (`FERRITE_DF_GQA8 != 0`), else fall back gracefully to
    /// `k.cross_self_attn`.
    fn attn_launch(&self) -> (&HipFunction, [u32; 3], [u32; 3]) {
        if self.use_gqa8_attn && DF_N_Q == 16 && DF_N_KV == 2 && DF_HEAD == 128 {
            if let Some(f) = self
                .gqa8_kernels
                .as_ref()
                .and_then(|t| t.kernel("ferrite_w87_dflash_cross_self_attn_gqa8_h128").ok())
            {
                return (f, [DF_N_KV as u32, DF_BLOCK as u32, 1], [256, 1, 1]);
            }
        }
        (
            self.k.cross_self_attn,
            [DF_N_Q as u32, DF_BLOCK as u32, 1],
            [32, 1, 1],
        )
    }

    /// Wave 89: select the 4-split GQA-8 attention + FWHT-i8 combine pair when
    /// both `FERRITE_DF_SPLITKV` and `FERRITE_DF_GQA8` are enabled and registered.
    fn splitkv_kernels(&self) -> Option<(&HipFunction, &HipFunction)> {
        if !self.df_splitkv || !self.use_gqa8_attn || DF_N_Q != 16 || DF_N_KV != 2 || DF_HEAD != 128
        {
            return None;
        }
        let tab = self.gqa8_kernels.as_ref()?;
        let f_split = tab.kernel("ferrite_w89_dflash_cross_self_attn_gqa8_splitkv").ok()?;
        let f_comb = tab.kernel("ferrite_w89_dflash_splitkv_combine_fwht_i8").ok()?;
        Some((f_split, f_comb))
    }

    /// Wave 89: emit `ferrite_w89_dflash_cross_self_attn_gqa8_splitkv` followed by
    /// `ferrite_w89_dflash_splitkv_combine_fwht_i8` on `stream`.
    #[allow(clippy::too_many_arguments)]
    fn launch_attn_splitkv(
        &self,
        stream: *mut c_void,
        f_split: &HipFunction,
        f_comb: &HipFunction,
        q_blk: u64,
        k_ctx: u64,
        v_ctx: u64,
        n_ctx_p: u64,
        out_i8: u64,
        out_scales: u64,
        out_bf16: u64,
        n_block: usize,
        causal_blk: u32,
    ) -> Result<(), RuntimeError> {
        const N_SPLITS: u32 = 4;
        let mut a = KernelArgs::new();
        a.push(q_blk)
            .push(k_ctx)
            .push(v_ctx)
            .push(0u64) // k_blk null: block K appended at k_ctx[n_ctx..]
            .push(0u64) // v_blk null: block V appended at v_ctx[n_ctx..]
            .push(n_ctx_p)
            .push(self.s.attn_part_o)
            .push(self.s.attn_part_ml)
            .push(n_block as u32)
            .push(N_SPLITS)
            .push(causal_blk)
            .push(DF_ATTN_SCALE);
        launch_kernel(
            f_split,
            [2, n_block as u32, N_SPLITS],
            [256, 1, 1],
            0,
            stream,
            &mut a,
        )?;
        let mut c = KernelArgs::new();
        c.push(self.s.attn_part_o)
            .push(self.s.attn_part_ml)
            .push(out_i8)
            .push(out_scales)
            .push(out_bf16)
            .push(n_block as u32)
            .push(N_SPLITS);
        launch_kernel(
            f_comb,
            [2, n_block as u32, 1],
            [256, 1, 1],
            0,
            stream,
            &mut c,
        )?;
        Ok(())
    }

    fn h2d(&self, dst: u64, src: &[u8]) -> Result<(), RuntimeError> {
        self.rt
            .memcpy_htod_async(dst as *mut c_void, src.as_ptr() as *const c_void, src.len(), self.stream)?;
        Ok(())
    }

    /// Wave 44B: stage the caller's block-embedding rows into the fixed
    /// `s.blk` plane (one async D2D copy of [DF_BLOCK, DF_HIDDEN] bf16).
    /// Kept OUTSIDE the hipGraph capture: the caller's emb pointer is the
    /// only per-call-varying device pointer, and freezing it in the tape is
    /// what made Wave 42B recapture mid-run.
    fn stage_block_emb(&self, block_emb_dev: u64) -> Result<(), RuntimeError> {
        if block_emb_dev == self.s.blk {
            return Ok(());
        }
        self.copy_bf16(block_emb_dev, self.s.blk, DF_BLOCK * DF_HIDDEN)
    }

    /// Wave 57B: lazily allocate the pinned draft-window staging and return
    /// its base pointer. Layout (bytes): 0 = pos/slot (DF_BLOCK * 2 u32),
    /// 64 = meta (3 u32: ctx_len, anchor, ring_start),
    /// 96 = batch anchors (<= DF_MAX_BATCH_SEQS i32),
    /// 128 = drafted-id readback (<= DF_MAX_BATCH_SEQS * 7 i32).
    fn draft_pin_ptr(&mut self) -> Result<*mut std::os::raw::c_void, RuntimeError> {
        if self.draft_pin.is_none() {
            self.draft_pin = Some(PinnedHost::alloc(&self.rt, 256)?);
        }
        Ok(self
            .draft_pin
            .as_mut()
            .ok_or_else(|| RuntimeError::Bindings("draft pinned staging".into()))?
            .as_mut_ptr())
    }

    /// Wave 42B: stage the block rope positions + constant block KV slots
    /// (`DF_WINDOW..DF_WINDOW+DF_BLOCK`) into the fixed `s.pos` plane.
    /// Kept OUTSIDE the hipGraph capture.
    fn stage_positions(&mut self, pos_start: usize) -> Result<(), RuntimeError> {
        let mut ps = [0u32; DF_BLOCK * 2];
        for i in 0..DF_BLOCK {
            ps[i] = (pos_start + i) as u32;
            ps[DF_BLOCK + i] = (DF_WINDOW + i) as u32;
        }
        let ptr = self.draft_pin_ptr()? as *mut u32;
        // Safety: the pinned buffer outlives the enqueued copy — every draft
        // entry ends in a stream_synchronize before this slot is written
        // again, and no other writer touches offset 0 in between.
        unsafe {
            std::ptr::copy_nonoverlapping(ps.as_ptr(), ptr, ps.len());
        }
        let src = unsafe { std::slice::from_raw_parts(ptr as *const u8, ps.len() * 4) };
        self.h2d(self.s.pos, src)
    }

    /// Wave 42B: stage the device-read scalars `[ctx_len, anchor, ring_start]`
    /// the attention and selector kernels dereference. Kept OUTSIDE the capture.
    pub fn stage_meta(&mut self, ctx_len: u32, anchor: u32) -> Result<(), RuntimeError> {
        let ring_start = self.ring_start() as u32;
        let ptr = self.draft_pin_ptr()? as *mut u32;
        unsafe {
            std::ptr::copy_nonoverlapping([ctx_len, anchor, ring_start].as_ptr(), ptr.add(16), 3);
        }
        let src = unsafe { std::slice::from_raw_parts((ptr as *mut u8).add(64), 12) };
        self.h2d(self.s.meta, src)
    }

    /// Wave 70C: stage positions, constant block KV slots, AND meta
    /// `[ctx_len, anchor, ring_start]` in ONE contiguous 76-byte pinned H2D
    /// transfer (`s.pos + 0..64` = pos/slot, `s.meta = s.pos + 64` = meta).
    fn stage_pos_and_meta(&mut self, pos_start: usize, ctx_len: u32, anchor: u32) -> Result<(), RuntimeError> {
        let ring_start = self.ring_start() as u32;
        let ptr = self.draft_pin_ptr()? as *mut u32;
        unsafe {
            for i in 0..DF_BLOCK {
                *ptr.add(i) = (pos_start + i) as u32;
                *ptr.add(DF_BLOCK + i) = (DF_WINDOW + i) as u32;
            }
            *ptr.add(16) = ctx_len;
            *ptr.add(17) = anchor;
            *ptr.add(18) = ring_start;
        }
        let src = unsafe { std::slice::from_raw_parts(ptr as *const u8, 76) };
        self.h2d(self.s.pos, src)
    }

    fn d2h(&self, dst: &mut [u8], src: u64) -> Result<(), RuntimeError> {
        self.rt
            .memcpy_dtoh_async(dst.as_mut_ptr() as *mut c_void, src as *const c_void, dst.len(), self.stream)?;
        Ok(())
    }

    /// bf16 [rows, cols] -> rotated-i8 + per-128 f32 scales on `stream`.
    fn quant_on(&self, stream: *mut c_void, x: u64, qi8: u64, qs: u64, cols: usize, rows: usize) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x).push(qi8).push(qs).push(cols as u32);
        launch_kernel(self.k.fwht_quant, [rows as u32, (cols / 128 / 16) as u32, 1], [512, 1, 1], 0, stream, &mut a)?;
        Ok(())
    }

    /// bf16 [rows, cols] -> rotated-i8 + per-128 f32 scales.
    fn quant(&self, x: u64, qi8: u64, qs: u64, cols: usize, rows: usize) -> Result<(), RuntimeError> {
        self.quant_on(self.stream, x, qi8, qs, cols, rows)
    }

    /// affine/fwht128 GEMM: x_i8 [t, k] x w [out, k] -> bf16 [t, out].
    /// Wave 45B: `site` routes this launch through the WMMA trunk twin when
    /// the runner's wmma mask has the bit set (context-phase callers pass
    /// W45_NONE).
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        t: usize,
        k: usize,
        out_dim: usize,
        site: u32,
    ) -> Result<(), RuntimeError> {
        if self.gemm_wmma(site, x, xs, w, out, k, out_dim, 0, t, None)? {
            return Ok(());
        }
        let mut a = KernelArgs::new();
        a.push(x).push(xs).push(w.codes).push(w.scales).push(out).push(k as u32).push(out_dim as u32);
        self.launch(self.k.affine_gemm, [((out_dim + 7) / 8) as u32, t as u32, 1], [256, 1, 1], &mut a)
    }

    /// Batched-T affine GEMM: all 8 block tokens in ONE weight pass.
    /// Requires t == 8. Wave 58B: the kernel k-tiles its LDS staging at
    /// 2048 columns, so the dynamic LDS need is 8 * min(k, 2048) (any k is
    /// launchable; larger k simply runs more tiles).
    /// BIT-identical to `gemm` for every token row.
    fn gemm_t8(
        &self,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        k: usize,
        out_dim: usize,
    ) -> Result<(), RuntimeError> {
        self.gemm_res(x, xs, w, out, k, out_dim, 0, 1, W45_GU)
    }

    /// Wave 70C: lazily create 4 auxiliary streams + 5 disable-timing events
    /// outside graph capture for multi-stream `hipGraph` fork/join.
    fn ensure_aux_streams(&mut self) -> Result<(), RuntimeError> {
        if !self.df_fork_join
            || !self.aux_streams.is_empty()
            || !self.rt.has_event_ops()
        {
            return Ok(());
        }
        for _ in 0..4 {
            self.aux_streams.push(HipStreamGuard::create(&self.rt)?);
        }
        for _ in 0..5 {
            self.aux_events
                .push(HipEventGuard::create_disable_timing(&self.rt)?);
        }
        Ok(())
    }

    /// Stream-parameterized `gemm_rows_t8`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_t8_on(
        &self,
        stream: *mut c_void,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        rows: usize,
        k: usize,
        out_dim: usize,
        split: Option<(&AffinePlane, u64, usize)>,
    ) -> Result<(), RuntimeError> {
        let (w_b, ws_b, out_b, split_row) = match split {
            Some((wb, ob, sr)) => (wb.codes, wb.scales, ob, sr),
            None => (0u64, 0u64, 0u64, 0usize),
        };
        let mut a = KernelArgs::new();
        a.push(x)
            .push(xs)
            .push(w.codes)
            .push(w.scales)
            .push(out)
            .push(k as u32)
            .push(out_dim as u32)
            .push(rows as u32)
            .push(0u64) // res
            .push(w_b)
            .push(ws_b)
            .push(out_b)
            .push(split_row as u32)
            .push(1u32); // t_chunks
        let grid_x = if split.is_none() && out_dim >= 2048 {
            ((out_dim + 15) / 16) as u32
        } else {
            ((out_dim + 7) / 8) as u32
        };
        launch_kernel(
            self.k.affine_gemm_t8,
            [grid_x, 1, 1],
            [256, 1, 1],
            rows * k.min(2048),
            stream,
            &mut a,
        )?;
        Ok(())
    }

    /// Wave 58B: single weight pass over `rows` (1..=8) activation rows via
    /// the k-tiled `affine_i8_gemm_t8` kernel (dynamic LDS rows * min(k,2048)).
    #[allow(clippy::too_many_arguments)]
    fn gemm_rows_t8(
        &self,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        rows: usize,
        k: usize,
        out_dim: usize,
        split: Option<(&AffinePlane, u64, usize)>,
    ) -> Result<(), RuntimeError> {
        self.gemm_rows_t8_on(self.stream, x, xs, w, out, rows, k, out_dim, split)
    }

    /// Batched-T affine GEMM with fused bf16 residual add (res != 0).
    /// Wave 40B: `t_chunks` folds C token chunks of 8 rows into ONE weight
    /// pass over the contiguous [t_chunks * 8, k] plane (bit-identical per
    /// row to t_chunks = 1). Wave 45B: `site` routes through the WMMA twin.
    #[allow(clippy::too_many_arguments)]
    fn gemm_res(
        &self,
        x: u64,
        xs: u64,
        w: &AffinePlane,
        out: u64,
        k: usize,
        out_dim: usize,
        res: u64,
        t_chunks: usize,
        site: u32,
    ) -> Result<(), RuntimeError> {
        if self.gemm_wmma(site, x, xs, w, out, k, out_dim, res, 8 * t_chunks, None)? {
            return Ok(());
        }
        let mut a = KernelArgs::new();
        a.push(x)
            .push(xs)
            .push(w.codes)
            .push(w.scales)
            .push(out)
            .push(k as u32)
            .push(out_dim as u32)
            .push(8u32)
            .push(res)
            .push(0u64)
            .push(0u64)
            .push(0u64)
            .push(0u32)
            .push(t_chunks as u32);
        let grid_x = if out_dim >= 2048 {
            ((out_dim + 15) / 16) as u32
        } else {
            ((out_dim + 7) / 8) as u32
        };
        launch_kernel(
            self.k.affine_gemm_t8,
            [grid_x, 1, 1],
            [256, 1, 1],
            // Wave 58B: the kernel k-tiles staging at 2048 columns, so the
            // dynamic LDS need is 8 * min(k, 2048) (dn 48 KiB -> 16 KiB:
            // 4 blocks/CU instead of 1).
            8 * k.min(2048),
            self.stream,
            &mut a,
        )?;
        Ok(())
    }

    /// rmsnorm rows with the plain (w + 0) gain.
    fn rmsnorm(&self, x: u64, w: u64, out: u64, rows: usize) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x).push(w).push(out).push(DF_EPS).push(DF_WADD).push(DF_HIDDEN as u32);
        self.launch(self.k.rmsnorm, [rows as u32, 1, 1], [256, 1, 1], &mut a)
    }

    /// Fused rmsnorm + fwht128-i8 quant for the DF_HIDDEN-column sites on `stream`.
    fn normquant_on(&self, stream: *mut c_void, x: u64, w: u64, qi8: u64, qs: u64, rows: usize) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x).push(w).push(qi8).push(qs).push(DF_EPS).push(DF_WADD).push(DF_HIDDEN as u32);
        launch_kernel(self.k.rmsnorm_quant, [rows as u32, 1, 1], [512, 1, 1], 0, stream, &mut a)?;
        Ok(())
    }

    /// Fused rmsnorm + fwht128-i8 quant for the DF_HIDDEN-column sites
    /// (Wave 28B; bit-identical to the rmsnorm-then-quant pair).
    fn normquant(&self, x: u64, w: u64, qi8: u64, qs: u64, rows: usize) -> Result<(), RuntimeError> {
        self.normquant_on(self.stream, x, w, qi8, qs, rows)
    }

    fn copy_bf16(&self, src: u64, dst: u64, n: usize) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(src).push(dst).push(n as u32);
        self.launch(self.k.copy_bf16, [((n / 8 + 255) / 256) as u32, 1, 1], [256, 1, 1], &mut a)
    }

    /// Plain bf16 GEMM (`gemm_nt`): out[t][n] = bf16(sum_k x[t][k] * w[n][k]).
    /// tokn rows starting at row 0 of `x`; dynamic LDS = tokn * k_dim * 2 bytes.
    fn bf16_gemm(
        &self,
        x: u64,
        w: u64,
        out: u64,
        k: usize,
        out_dim: usize,
        tokn: usize,
    ) -> Result<(), RuntimeError> {
        self.bf16_gemm_on(self.stream, x, w, out, k, out_dim, tokn)
    }

    fn bf16_gemm_on(
        &self,
        stream: *mut c_void,
        x: u64,
        w: u64,
        out: u64,
        k: usize,
        out_dim: usize,
        tokn: usize,
    ) -> Result<(), RuntimeError> {
        let wmma_ok = tokn <= 8
            && k % 128 == 0
            && (out_dim == DF_SEL_RANK || (self.df_conv_wmma && out_dim == 512));
        let (grid_x, block_x, lds) = if wmma_ok {
            ((out_dim / 16) as u32, 256u32, 4096)
        } else {
            // Wave 70C: zero-LDS scalar path runs 4 waves/block (grid=128 on conv_proj).
            (((out_dim + 3) / 4) as u32, 128u32, 0)
        };
        let mut a = KernelArgs::new();
        a.push(x).push(w).push(out).push(k as u32).push(out_dim as u32).push(tokn as u32);
        launch_kernel(
            self.k.bf16_gemm,
            [grid_x, 1, 1],
            [block_x, 1, 1],
            lds,
            stream,
            &mut a,
        )?;
        Ok(())
    }

    /// Wave 40B: batched bf16 GEMM (`ferrite_dflash_bf16_gemm_t32`): one weight
    /// pass folds `t_chunks` token chunks of `tokn` rows over the
    /// contiguous [t_chunks * tokn, k] plane (bit-identical per row to
    /// `bf16_gemm`). Dynamic LDS stays tokn * k_dim * 2 bytes.
    fn bf16_gemm_batched(
        &self,
        x: u64,
        w: u64,
        out: u64,
        k: usize,
        out_dim: usize,
        tokn: usize,
        t_chunks: usize,
    ) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(w)
            .push(out)
            .push(k as u32)
            .push(out_dim as u32)
            .push(tokn as u32)
            .push(t_chunks as u32);
        launch_kernel(
            self.k.bf16_gemm_t32,
            [((out_dim + 7) / 8) as u32, 1, 1],
            [256, 1, 1],
            tokn * k * 2,
            self.stream,
            &mut a,
        )?;
        Ok(())
    }

    /// One `dflash_conv` half: `base` already sliced to the prepare rows
    /// (coef_off 0) or the finish rows (coef_off taps*NG, base +8192 B);
    /// `out` must not alias the input rows.
    fn conv(
        &self,
        x: u64,
        coef: u64,
        base: u64,
        out: u64,
        res: u64,
        qi8: u64,
        qs: u64,
        coef_off: u32,
        norm_w: u64,
        norm_out: u64,
    ) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(coef)
            .push(base)
            .push(out)
            .push(res)
            .push(qi8)
            .push(qs)
            .push(DF_CONV_COEF as u32)
            .push(coef_off)
            .push(DF_CONV_NG as u32)
            .push(DF_BLOCK as u32)
            .push(norm_w)
            .push(norm_out)
            .push(DF_EPS)
            .push(DF_WADD);
        self.launch(self.k.conv, [DF_BLOCK as u32, 1, 1], [256, 1, 1], &mut a)
    }

    /// Wave 90: resolve an optional Wave 90 DFlash2 conv kernel when
    /// `FERRITE_W90_DF_CONV` is enabled and the symbol exists in the bundle.
    fn w90_conv_kernel(&self, name: &str) -> Option<&HipFunction> {
        if !self.df_w90_conv {
            return None;
        }
        self.gqa8_kernels.as_ref()?.kernel(name).ok()
    }

    /// Wave 90: fused conv_proj (WMMA bf16 GEMM) + conv_prepare + FWHT-128 +
    /// i8 quant (`ferrite_w90_dflash_conv_proj_prep_quant_i8`).
    #[allow(clippy::too_many_arguments)]
    fn launch_w90_conv_proj_prep(
        &self,
        f: &HipFunction,
        x: u64,
        w: u64,
        base: u64,
        coef: u64,
        qi8: u64,
        qs: u64,
    ) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(w)
            .push(base)
            .push(coef)
            .push(qi8)
            .push(qs)
            .push(DF_HIDDEN as u32)
            .push(DF_CONV_COEF as u32)
            .push(DF_CONV_NG as u32)
            .push(DF_BLOCK as u32)
            .push(DF_BLOCK as u32);
        let grid_x = ((DF_HIDDEN / 128) + (DF_CONV_COEF - 2 * DF_CONV_NG) / 16) as u32;
        self.launch(f, [grid_x, 1, 1], [256, 1, 1], &mut a)
    }

    /// Wave 90: specialized conv_finish + residual add + RMSNorm
    /// (`ferrite_w90_dflash_conv_add_rmsnorm`). Requires `x`, `res`, `out` disjoint.
    #[allow(clippy::too_many_arguments)]
    fn launch_w90_conv_add_rmsnorm(
        &self,
        f: &HipFunction,
        x: u64,
        coef: u64,
        base: u64,
        res: u64,
        norm_w: u64,
        out: u64,
        norm_out: u64,
        tokn: usize,
    ) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(coef)
            .push(base)
            .push(res)
            .push(norm_w)
            .push(out)
            .push(norm_out)
            .push(DF_HIDDEN as u32)
            .push(DF_CONV_COEF as u32)
            .push((DF_CONV_TAPS * DF_CONV_NG) as u32)
            .push(DF_CONV_NG as u32)
            .push(DF_BLOCK as u32)
            .push(DF_EPS)
            .push(DF_WADD);
        self.launch(f, [tokn as u32, 1, 1], [256, 1, 1], &mut a)
    }

    /// Wave 90: zero-LDS standalone conv_prepare + FWHT-128 + i8 quant
    /// (`ferrite_w90_dflash_conv_had_quant_i8`).
    #[allow(clippy::too_many_arguments)]
    fn launch_w90_conv_had_quant(
        &self,
        f: &HipFunction,
        x: u64,
        coef: u64,
        base: u64,
        qi8: u64,
        qs: u64,
        rows: usize,
    ) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(coef)
            .push(base)
            .push(qi8)
            .push(qs)
            .push(DF_HIDDEN as u32)
            .push(DF_CONV_COEF as u32)
            .push(0u32)
            .push(DF_CONV_NG as u32)
            .push(DF_BLOCK as u32);
        self.launch(
            f,
            [rows as u32, (DF_HIDDEN / 256) as u32, 1],
            [64, 1, 1],
            &mut a,
        )
    }

    /// C=1 conv_proj + conv_prepare + FWHT-i8 quant, using Wave 90 fused
    /// kernel when available.
    fn conv_prep(&self, proj_w: u64, conv_base: u64) -> Result<(), RuntimeError> {
        if let Some(f) = self.w90_conv_kernel("ferrite_w90_dflash_conv_proj_prep_quant_i8") {
            return self.launch_w90_conv_proj_prep(
                f,
                self.s.h,
                proj_w,
                conv_base,
                self.s.coef,
                self.s.qi8,
                self.s.qs,
            );
        }
        self.bf16_gemm(
            self.s.h,
            proj_w,
            self.s.coef,
            DF_HIDDEN,
            DF_CONV_COEF,
            DF_BLOCK,
        )?;
        self.conv(
            self.s.h,
            self.s.coef,
            conv_base,
            0,
            0,
            self.s.qi8,
            self.s.qs,
            0,
            0,
            0,
        )
    }

    /// C=1 conv_finish + residual add + optional RMSNorm, using Wave 90
    /// minimal-LDS kernel when available (all callers pass disjoint `x`,
    /// `res`, `out`).
    #[allow(clippy::too_many_arguments)]
    fn conv_finish(
        &self,
        x: u64,
        base_finish: u64,
        out: u64,
        res: u64,
        norm_w: u64,
        norm_out: u64,
    ) -> Result<(), RuntimeError> {
        if let Some(f) = self.w90_conv_kernel("ferrite_w90_dflash_conv_add_rmsnorm") {
            return self.launch_w90_conv_add_rmsnorm(
                f,
                x,
                self.s.coef,
                base_finish,
                res,
                norm_w,
                out,
                norm_out,
                DF_BLOCK,
            );
        }
        self.conv(
            x,
            self.s.coef,
            base_finish,
            out,
            res,
            0,
            0,
            (DF_CONV_TAPS * DF_CONV_NG) as u32,
            norm_w,
            norm_out,
        )
    }

    /// Context pass: `taps_dev` holds `n_ctx` rows of the tap concat
    /// `[n_ctx, DF_K_FC]` bf16 (trunk layers [19,23,27,31,35] concatenated
    /// ascending, exactly the live `dflash_src` layout) for the committed
    /// token positions `start_pos - n_ctx .. start_pos - 1`. Projects
    /// `dflash.fc` + `dflash.hidden_norm`, then each layer's `attn_k` /
    /// `attn_v` (k_norm + NeoX RoPE) into the sliding window.
    pub fn ingest_context_taps(
        &mut self,
        taps_dev: u64,
        n_ctx: usize,
        start_pos: usize,
    ) -> Result<(), RuntimeError> {
        if n_ctx == 0 || n_ctx > DF_BLOCK {
            return Err(RuntimeError::Geometry(format!(
                "ingest n_ctx {n_ctx} not in 1..={DF_BLOCK}"
            )));
        }
        if start_pos < n_ctx {
            return Err(RuntimeError::Geometry(format!(
                "start_pos {start_pos} < n_ctx {n_ctx}"
            )));
        }
        // Wave 78A: `ferrite_dflash_qknorm_rope_h128` computes on-the-fly RoPE
        // above `DF_ROPE_POS`, so positions up to 640K+ are valid.

        // Wave 47B: stage positions/slots FIRST. A pageable H2D behaves as
        // an implicit stream wait in the ROCm runtime; keeping it in the
        // middle of the ingest launch burst serialized the quant/gemm work
        // ahead of it. The values depend only on `kv_cursor` + args, so
        // hoisting changes nothing the kernels observe (bit-exact).
        // Wave 57B: pinned H2D through the ingest ps plane (was pageable;
        // the implicit stream wait it caused fell inside the next draft
        // window — same fix Wave 54B applied to the batched ingest).
        let pin_ptr = self.ing_ps_pin_slot()?;
        // Safety: each slot holds `INGEST_PREFILL_MAX_T * 2` u32s
        // (>= `DF_BLOCK * 2`), and `n_ctx <= DF_BLOCK`.
        unsafe {
            for i in 0..n_ctx {
                *pin_ptr.add(i) = (start_pos - n_ctx + i) as u32;
                *pin_ptr.add(DF_BLOCK + i) = ((self.kv_cursor + i) % DF_WINDOW) as u32;
            }
        }
        let src = unsafe { std::slice::from_raw_parts(pin_ptr as *const u8, DF_BLOCK * 2 * 4) };
        self.h2d(self.s.pos, src)?;

        // Wave 55B: hipGraph capture of the whole C=1 ingest burst (the 13
        // eager launches the ferrited decode loop paid every step), same
        // deferred-capture discipline as the Wave 54B batched tape: keyed by
        // (taps_dev, n_ctx), eager on the first call per key, capture on the
        // second, replay after. Every pointer is a fixed scratch/binding
        // plane or `taps_dev` (part of the key); the per-call pos/slot VALUES
        // cross via the H2D staged ABOVE outside the tape; grids depend only
        // on n_ctx. `FERRITE_NO_INGEST_GRAPH=1` keeps the eager path for A/B.
        self.ensure_aux_streams()?;
        let graph_ok = std::env::var_os("FERRITE_NO_INGEST_GRAPH").is_none();
        let key = (taps_dev, n_ctx);
        if graph_ok {
            let mut slot = self.graphs_ingest_c1.remove(&key).unwrap_or_default();
            match slot.step() {
                SlotStep::Replay => slot.replay(self.stream)?,
                SlotStep::Capture => {
                    self.rt
                        .stream_begin_capture_raw(self.stream, HipStreamCaptureMode::ThreadLocal)?;
                    let taped = self.ingest_tape_c1(taps_dev, n_ctx);
                    let graph = HipRuntime::stream_end_capture_raw(&self.rt, self.stream)?;
                    taped?;
                    let exec = graph.instantiate()?;
                    self.ingest_captures += 1;
                    slot.graph = Some(exec);
                    slot.replay(self.stream)?;
                }
                SlotStep::Eager => self.ingest_tape_c1(taps_dev, n_ctx)?,
            }
            self.graphs_ingest_c1.insert(key, slot);
        } else {
            self.ingest_tape_c1(taps_dev, n_ctx)?;
        }
        self.ctx_len = (self.ctx_len + n_ctx).min(DF_WINDOW);
        self.kv_cursor = (self.kv_cursor + n_ctx) % DF_WINDOW;
        Ok(())
    }

    /// Wave 84 / Wave 88: rotating `INGEST_PREFILL_MAX_T * 2` u32 slot inside
    /// `ing_ps_pin` (16 slots) so back-to-back async H2D copies during prefill
    /// never race with the CPU overwriting the previous call's staging.
    fn ing_ps_pin_slot(&mut self) -> Result<*mut u32, RuntimeError> {
        const PIN_SLOTS: usize = 16;
        const SLOT_U32S: usize = INGEST_PREFILL_MAX_T * 2;
        if self.ing_ps_pin.is_none() {
            self.ing_ps_pin = Some(PinnedHost::alloc(&self.rt, PIN_SLOTS * SLOT_U32S * 4)?);
        }
        let slot = self.ing_pin_slot;
        self.ing_pin_slot = (slot + 1) % PIN_SLOTS;
        let base = self
            .ing_ps_pin
            .as_mut()
            .ok_or_else(|| RuntimeError::Bindings("ingest ps pinned staging".into()))?
            .as_mut_ptr() as *mut u32;
        Ok(unsafe { base.add(slot * SLOT_U32S) })
    }

    /// Wave 84: wide prefill context-tap ingestion (`1..=INGEST_PREFILL_MAX_T`
    /// tokens per call; `pos_start` is the first token's absolute RoPE
    /// position). Enqueues directly on `self.stream` without inserting
    /// per-offset entries into `graphs_ingest_c1`, routing `dflash.fc` and the
    /// 5-layer K+V GEMMs through `w45_wmma` when `n_ctx >= 16`. Leaves the
    /// `n_ctx <= DF_BLOCK` graphed decode fast path untouched.
    pub fn ingest_context_taps_prefill(
        &mut self,
        taps_dev: u64,
        n_ctx: usize,
        pos_start: usize,
        row_stride_bytes: usize,
    ) -> Result<(), RuntimeError> {
        if n_ctx == 0 || n_ctx > INGEST_PREFILL_MAX_T {
            return Err(RuntimeError::Geometry(format!(
                "prefill ingest n_ctx {n_ctx} not in 1..={INGEST_PREFILL_MAX_T}"
            )));
        }
        let tight_stride = DF_K_FC * 2;
        if row_stride_bytes < tight_stride {
            return Err(RuntimeError::Geometry(format!(
                "prefill ingest row_stride_bytes {row_stride_bytes} < {tight_stride}"
            )));
        }

        let slot_ptr = self.ing_ps_pin_slot()?;
        unsafe {
            for i in 0..n_ctx {
                *slot_ptr.add(i) = (pos_start + i) as u32;
                *slot_ptr.add(INGEST_PREFILL_MAX_T + i) =
                    ((self.kv_cursor + i) % DF_WINDOW) as u32;
            }
        }
        let src = unsafe {
            std::slice::from_raw_parts(slot_ptr as *const u8, INGEST_PREFILL_MAX_T * 2 * 4)
        };
        self.h2d(self.s.ing_pos, src)?;

        if row_stride_bytes == tight_stride {
            self.quant(taps_dev, self.s.qi8, self.s.qs, DF_K_FC, n_ctx)?;
        } else {
            let qs_row_bytes = (DF_K_FC / 128) * 4;
            for r in 0..n_ctx {
                self.quant(
                    taps_dev + (r * row_stride_bytes) as u64,
                    self.s.qi8 + (r * DF_K_FC) as u64,
                    self.s.qs + (r * qs_row_bytes) as u64,
                    DF_K_FC,
                    1,
                )?;
            }
        }

        let wmma_fn = self.wmma_fn.unwrap_or(self.k.w45_wmma);
        if n_ctx >= 16 {
            let fc_waves = if n_ctx >= 64 { 8 } else { 4 };
            self.launch_w45_wmma(
                wmma_fn,
                self.s.qi8,
                self.s.qs,
                &self.b.fc,
                self.s.c,
                DF_K_FC,
                DF_HIDDEN,
                0,
                n_ctx,
                None,
                fc_waves,
            )?;
        } else if n_ctx <= DF_BLOCK {
            self.gemm_rows_t8(
                self.s.qi8,
                self.s.qs,
                &self.b.fc,
                self.s.c,
                n_ctx,
                DF_K_FC,
                DF_HIDDEN,
                None,
            )?;
        } else {
            self.gemm(
                self.s.qi8,
                self.s.qs,
                &self.b.fc,
                self.s.c,
                n_ctx,
                DF_K_FC,
                DF_HIDDEN,
                W45_NONE,
            )?;
        }

        self.normquant(self.s.c, self.b.hidden_norm, self.s.qi8, self.s.qs, n_ctx)?;

        let dk = DF_N_KV * DF_HEAD;
        let kv_slice_bytes = (n_ctx * dk * 2) as u64;
        let kv_waves = if n_ctx >= 64 { 4 } else { 2 };
        for l in 0..DF_LAYERS {
            let lay = &self.b.layers[l];
            let k_dst = self.s.gu + (l as u64) * 2 * kv_slice_bytes;
            let v_dst = k_dst + kv_slice_bytes;
            if n_ctx >= 16 {
                self.launch_w45_wmma(
                    wmma_fn,
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_k,
                    k_dst,
                    DF_HIDDEN,
                    2 * dk,
                    0,
                    n_ctx,
                    Some((&lay.attn_v, v_dst, dk)),
                    kv_waves,
                )?;
            } else if n_ctx <= DF_BLOCK {
                self.gemm_rows_t8(
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_k,
                    k_dst,
                    n_ctx,
                    DF_HIDDEN,
                    2 * dk,
                    Some((&lay.attn_v, v_dst, dk)),
                )?;
            } else {
                self.gemm(
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_k,
                    k_dst,
                    n_ctx,
                    DF_HIDDEN,
                    dk,
                    W45_NONE,
                )?;
                self.gemm(
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_v,
                    v_dst,
                    n_ctx,
                    DF_HIDDEN,
                    dk,
                    W45_NONE,
                )?;
            }
            let mut a = KernelArgs::new();
            a.push(self.s.h)
                .push(k_dst)
                .push(v_dst)
                .push(lay.attn_k_norm)
                .push(lay.attn_k_norm)
                .push(self.s.cos)
                .push(self.s.sin)
                .push(self.s.ing_pos)
                .push(self.s.ing_slot)
                .push(self.s.q)
                .push(self.s.win_k[l])
                .push(self.s.win_v[l])
                .push(DF_EPS)
                .push(DF_WADD)
                .push(0u32)
                .push(DF_N_KV as u32)
                .push(DF_WINDOW as u32)
                .push(0u32)
                .push(0u32);
            self.launch(
                self.k.qknorm_rope,
                [n_ctx as u32, (2 * DF_N_KV) as u32, 1],
                [32, 1, 1],
                &mut a,
            )?;
        }

        self.ctx_len = (self.ctx_len + n_ctx).min(DF_WINDOW);
        self.kv_cursor = (self.kv_cursor + n_ctx) % DF_WINDOW;
        Ok(())
    }

    /// Steps 1..4 of C=1 context ingest on `stream`: quantize `n_rows` tap
    /// rows -> `dflash.fc` -> `dflash.hidden_norm` -> 5-layer K+V GEMM into
    /// `self.s.gu` (with fixed `DF_BLOCK = 8` row stride per layer).
    fn ingest_fc_kv_tape_on(
        &self,
        stream: *mut c_void,
        taps_dev: u64,
        n_rows: usize,
    ) -> Result<(), RuntimeError> {
        self.quant_on(stream, taps_dev, self.s.qi8, self.s.qs, DF_K_FC, n_rows)?;
        self.gemm_rows_t8_on(
            stream,
            self.s.qi8,
            self.s.qs,
            &self.b.fc,
            self.s.c,
            n_rows,
            DF_K_FC,
            DF_HIDDEN,
            None,
        )?;
        self.normquant_on(stream, self.s.c, self.b.hidden_norm, self.s.qi8, self.s.qs, n_rows)?;

        let dk = DF_N_KV * DF_HEAD;
        if std::env::var_os("FERRITE_NO_PACKED_INGEST").is_some() {
            let kv_slice_bytes = (DF_BLOCK * dk * 2) as u64;
            for l in 0..DF_LAYERS {
                let lay = &self.b.layers[l];
                let k_dst = self.s.gu + (l as u64) * 2 * kv_slice_bytes;
                let v_dst = k_dst + kv_slice_bytes;
                self.gemm_rows_t8_on(
                    stream,
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_k,
                    k_dst,
                    n_rows,
                    DF_HIDDEN,
                    2 * dk,
                    Some((&lay.attn_v, v_dst, dk)),
                )?;
            }
        } else {
            let blks_per_layer = ((2 * dk + 7) / 8) as u32;
            let mut ka = KernelArgs::new();
            ka.push(self.s.qi8)
                .push(self.s.qs)
                .push(self.s.ing_desc)
                .push(0u64)
                .push(0u64)
                .push(DF_HIDDEN as u32)
                .push((2 * dk) as u32)
                .push(n_rows as u32)
                .push(0u64)
                .push(0u64)
                .push(0u64)
                .push(0u64)
                .push(0xFFFF_FFFFu32)
                .push(1u32);
            launch_kernel(
                self.k.affine_gemm_t8,
                [(DF_LAYERS as u32) * blks_per_layer, 1, 1],
                [256, 1, 1],
                n_rows * DF_HIDDEN,
                stream,
                &mut ka,
            )?;
        }
        Ok(())
    }

    /// Step 5 of C=1 context ingest on `stream`: k_norm + NeoX RoPE + store
    /// `0..n_commit` rows from `self.s.gu` into `win_k` / `win_v` using
    /// positions/slots staged in `self.s.pos` / `self.s.slot`.
    fn ingest_qknorm_rope_on(
        &self,
        stream: *mut c_void,
        n_commit: usize,
    ) -> Result<(), RuntimeError> {
        let dk = DF_N_KV * DF_HEAD;
        if std::env::var_os("FERRITE_NO_PACKED_INGEST").is_some() {
            let kv_slice_bytes = (DF_BLOCK * dk * 2) as u64;
            for l in 0..DF_LAYERS {
                let lay = &self.b.layers[l];
                let k_dst = self.s.gu + (l as u64) * 2 * kv_slice_bytes;
                let v_dst = k_dst + kv_slice_bytes;
                let mut a = KernelArgs::new();
                a.push(self.s.h)
                    .push(k_dst)
                    .push(v_dst)
                    .push(lay.attn_k_norm)
                    .push(lay.attn_k_norm)
                    .push(self.s.cos)
                    .push(self.s.sin)
                    .push(self.s.pos)
                    .push(self.s.slot)
                    .push(self.s.q)
                    .push(self.s.win_k[l])
                    .push(self.s.win_v[l])
                    .push(DF_EPS)
                    .push(DF_WADD)
                    .push(0u32)
                    .push(DF_N_KV as u32)
                    .push(DF_WINDOW as u32)
                    .push(0u32)
                    .push(0u32);
                launch_kernel(
                    self.k.qknorm_rope,
                    [n_commit as u32, (2 * DF_N_KV) as u32, 1],
                    [32, 1, 1],
                    0,
                    stream,
                    &mut a,
                )?;
            }
        } else {
            let mut qa = KernelArgs::new();
            qa.push(self.s.h)
                .push(0u64)
                .push(0u64)
                .push(0u64)
                .push(0u64)
                .push(self.s.cos)
                .push(self.s.sin)
                .push(self.s.pos)
                .push(self.s.slot)
                .push(self.s.q)
                .push(self.s.ing_desc)
                .push(0u64)
                .push(DF_EPS)
                .push(DF_WADD)
                .push(0u32)
                .push(DF_N_KV as u32)
                .push(DF_WINDOW as u32)
                .push(0xFFFF_FFFFu32)
                .push(0u32);
            launch_kernel(
                self.k.qknorm_rope,
                [n_commit as u32, (DF_LAYERS * 2 * DF_N_KV) as u32, 1],
                [32, 1, 1],
                0,
                stream,
                &mut qa,
            )?;
        }
        Ok(())
    }

    /// Workstream 1: asynchronously project `n_rows` (`1..=DF_BLOCK`) context
    /// taps on `aux_stream` (steps 1..4 of C=1 ingest: `quant -> fc ->
    /// hidden_norm -> 5-layer K/V GEMM` into `self.s.gu` with `DF_BLOCK = 8`
    /// row stride), waiting on `tap_ready_event` if non-null and recording
    /// `ingest_done_event` on `aux_stream` if non-null. Uses deferred hipGraph
    /// capture in `graphs_ingest_fc_kv`. Does not touch `s.pos`, `ctx_len`, or
    /// `kv_cursor`.
    pub fn ingest_fc_kv_async(
        &mut self,
        taps_dev: u64,
        n_rows: usize,
        aux_stream: *mut c_void,
        tap_ready_event: *mut c_void,
        ingest_done_event: *mut c_void,
    ) -> Result<(), RuntimeError> {
        if n_rows == 0 || n_rows > DF_BLOCK {
            return Err(RuntimeError::Geometry(format!(
                "ingest_fc_kv_async n_rows {n_rows} not in 1..={DF_BLOCK}"
            )));
        }
        if !tap_ready_event.is_null() {
            self.rt.stream_wait_event(aux_stream, tap_ready_event, 0)?;
        }
        let graph_ok = std::env::var_os("FERRITE_NO_INGEST_GRAPH").is_none();
        let key = (taps_dev, n_rows);
        if graph_ok {
            let mut slot = self.graphs_ingest_fc_kv.remove(&key).unwrap_or_default();
            match slot.step() {
                SlotStep::Replay => slot.replay(aux_stream)?,
                SlotStep::Capture => {
                    self.rt
                        .stream_begin_capture_raw(aux_stream, HipStreamCaptureMode::ThreadLocal)?;
                    let taped = self.ingest_fc_kv_tape_on(aux_stream, taps_dev, n_rows);
                    let graph = HipRuntime::stream_end_capture_raw(&self.rt, aux_stream)?;
                    taped?;
                    let exec = graph.instantiate()?;
                    self.ingest_captures += 1;
                    slot.graph = Some(exec);
                    slot.replay(aux_stream)?;
                }
                SlotStep::Eager => self.ingest_fc_kv_tape_on(aux_stream, taps_dev, n_rows)?,
            }
            self.graphs_ingest_fc_kv.insert(key, slot);
        } else {
            self.ingest_fc_kv_tape_on(aux_stream, taps_dev, n_rows)?;
        }
        if !ingest_done_event.is_null() {
            self.rt.event_record(ingest_done_event, aux_stream)?;
        }
        Ok(())
    }

    /// Workstream 1: commit `0..n_commit` (`<= DF_BLOCK`) pre-projected K/V rows
    /// from `self.s.gu` into the circular `win_k` / `win_v` ring on
    /// `self.stream` via one `qknorm_rope` launch, after waiting on
    /// `ingest_done_event` (if non-null). Committed token positions are
    /// `start_pos - n_commit .. start_pos - 1`.
    pub fn commit_ingested_kv(
        &mut self,
        n_commit: usize,
        start_pos: usize,
        ingest_done_event: *mut c_void,
    ) -> Result<(), RuntimeError> {
        if !ingest_done_event.is_null() {
            self.rt.stream_wait_event(self.stream, ingest_done_event, 0)?;
        }
        if n_commit == 0 {
            return Ok(());
        }
        if n_commit > DF_BLOCK {
            return Err(RuntimeError::Geometry(format!(
                "commit_ingested_kv n_commit {n_commit} > {DF_BLOCK}"
            )));
        }
        if start_pos < n_commit {
            return Err(RuntimeError::Geometry(format!(
                "commit_ingested_kv start_pos {start_pos} < n_commit {n_commit}"
            )));
        }
        let pin_ptr = self.ing_ps_pin_slot()?;
        unsafe {
            for i in 0..n_commit {
                *pin_ptr.add(i) = (start_pos - n_commit + i) as u32;
                *pin_ptr.add(DF_BLOCK + i) = ((self.kv_cursor + i) % DF_WINDOW) as u32;
            }
        }
        let src = unsafe { std::slice::from_raw_parts(pin_ptr as *const u8, DF_BLOCK * 2 * 4) };
        self.h2d(self.s.pos, src)?;
        self.ingest_qknorm_rope_on(self.stream, n_commit)?;
        self.ctx_len = (self.ctx_len + n_commit).min(DF_WINDOW);
        self.kv_cursor = (self.kv_cursor + n_commit) % DF_WINDOW;
        Ok(())
    }

    /// Wave 55B: the capture-safe C=1 ingest launch burst (everything after
    /// the pos/slot staging in [`Self::ingest_context_taps`]).
    fn ingest_tape_c1(&self, taps_dev: u64, n_ctx: usize) -> Result<(), RuntimeError> {
        self.ingest_fc_kv_tape_on(self.stream, taps_dev, n_ctx)?;
        self.ingest_qknorm_rope_on(self.stream, n_ctx)
    }

    /// Wave 51B — batched context pass: compacts the committed tap rows of
    /// all `C` sequences into one plane and runs the quantize / `dflash.fc`
    /// / hidden-norm / per-layer `attn_k` / `attn_v` chain ONCE over
    /// `M = sum(n_ctxs) <= C * DF_BLOCK` rows instead of the full 13-launch
    /// chain per sequence (the `ferrited` draft window ended up paying the GPU
    /// tail of `C` sequential ingest bursts). The per-layer `qknorm_rope`
    /// launches stay per-sequence (each sequence owns its sliding window and
    /// slot plane). Every kernel here is row-independent, so the result is
    /// BIT-identical to calling [`Self::ingest_context_taps`] per sequence.
    pub fn ingest_context_taps_batch(
        runners: &mut [Dflash2Runner<'_>],
        taps_base: u64,
        n_ctxs: &[usize],
        start_positions: &[usize],
    ) -> Result<(), RuntimeError> {
        let c = runners.len();
        if c == 0 || c > DF_MAX_BATCH_SEQS {
            return Err(RuntimeError::Geometry(format!(
                "batch ingest c = {c} not in 1..={DF_MAX_BATCH_SEQS}"
            )));
        }
        if n_ctxs.len() != c || start_positions.len() != c {
            return Err(RuntimeError::Geometry(
                "batch ingest args: n_ctxs/start_positions length mismatch".into(),
            ));
        }
        // Wave 73B: delegate C == 1 directly to the graphed 2-launch packed
        // `ingest_tape_c1` path instead of going through the multi-seq
        // `ingest_tape_batched` path (eliminates redundant taps copy,
        // per-row `affine_gemm` weight passes, and 5x unmerged `qknorm_rope`).
        if c == 1 {
            if n_ctxs[0] == 0 {
                return Ok(());
            }
            return runners[0].ingest_context_taps(taps_base, n_ctxs[0], start_positions[0]);
        }
        let bs = runners[0]
            .batch
            .ok_or_else(|| RuntimeError::Bindings("batch scratch not attached".into()))?;
        // Validation, window management and combined pos/slot staging, in
        // the same order the per-sequence ingest performs them. Wave 54B:
        // the taps D2D copies moved INTO the capture-safe tape
        // (`ingest_tape_batched`); their sizes and pointers depend only on
        // the key tuple, so the frozen grids stay bit-exact.
        let mut ps = vec![0u32; DF_MAX_BATCH_SEQS * DF_BLOCK * 2];
        let mut offs = [0usize; DF_MAX_BATCH_SEQS];
        let mut cur = 0usize;
        for s in 0..c {
            let n = n_ctxs[s];
            let start = start_positions[s];
            offs[s] = cur;
            if n == 0 {
                continue;
            }
            if n > DF_BLOCK {
                return Err(RuntimeError::Geometry(format!(
                    "ingest n_ctx {n} not in 1..={DF_BLOCK}"
                )));
            }
            if start < n {
                return Err(RuntimeError::Geometry(format!(
                    "start_pos {start} < n_ctx {n}"
                )));
            }
            for i in 0..n {
                ps[s * DF_BLOCK + i] = (start - n + i) as u32;
                ps[DF_MAX_BATCH_SEQS * DF_BLOCK + s * DF_BLOCK + i] =
                    ((runners[s].kv_cursor + i) % DF_WINDOW) as u32;
            }
            cur += n;
        }
        let m = cur;
        if m == 0 {
            return Ok(());
        }
        // Wave 54B: pack the cross-layer attn weight planes once (20 D2D
        // copies, before any tape captures so the packed pointers are
        // stable). Bit-exact: affine_gemm's output cell (r, c) depends only
        // on weight row c, so a row-concatenated plane yields the same
        // values as the 2 * DF_LAYERS per-layer GEMMs.
        if !runners[0].ing_pack_done {
            let codes_b = DF_N_KV * DF_HEAD * DF_HIDDEN; // i8 bytes per layer block
            let scales_b = DF_N_KV * DF_HEAD * (DF_HIDDEN / 128) * 2;
            for l in 0..DF_LAYERS {
                let ak = runners[0].b.layers[l].attn_k;
                let av = runners[0].b.layers[l].attn_v;
                runners[0].copy_bf16(ak.codes, bs.ing_kc + (l * codes_b) as u64, codes_b / 2)?;
                runners[0].copy_bf16(ak.scales, bs.ing_ks + (l * scales_b) as u64, scales_b / 2)?;
                runners[0].copy_bf16(av.codes, bs.ing_vc + (l * codes_b) as u64, codes_b / 2)?;
                runners[0].copy_bf16(av.scales, bs.ing_vs + (l * scales_b) as u64, scales_b / 2)?;
            }
            runners[0].ing_pack_done = true;
        }
        // Wave 54B: ONE pinned pos/slot H2D replaces the pageable one (a
        // pageable H2D behaves as an implicit stream wait in the ROCm
        // runtime; the bubble it caused fell inside the next draft window).
        // Kept OUTSIDE the capture: contents vary per call, the plane
        // pointer is fixed.
        let pin_ptr = runners[0].ing_ps_pin_slot()?;
        {
            let (rt, stream) = (runners[0].rt.clone(), runners[0].stream);
            let dst = unsafe {
                std::slice::from_raw_parts_mut(pin_ptr, ps.len())
            };
            dst.copy_from_slice(&ps);
            rt.memcpy_htod_async(bs.ing_ps as *mut c_void, pin_ptr as *const c_void, ps.len() * 4, stream)?;
        }
        // Wave 52B: route the fc GEMM through the WMMA twin when the batch
        // is wide enough (M >= 4 rows share one 16-row weight pass) and the
        // WMMA trunk is armed (bit W45_FC of the mask). Small batches and
        // the C = 1 scalar path stay on the per-row scalar GEMM.
        let fc_site = if m >= 4 { W45_FC } else { W45_NONE };
        // Wave 54B: capture the fixed launch burst in a hipGraph keyed by
        // the exact geometry (taps_base, n_ctxs, c) — same deferred-capture
        // contract as the draft tapes (eager on first call per key, capture
        // on the second, replay after). `FERRITE_NO_INGEST_GRAPH=1` keeps the
        // eager path for the A/B.
        let graph_ok = std::env::var_os("FERRITE_NO_INGEST_GRAPH").is_none();
        let mut n4 = [0u32; 4];
        for s in 0..c {
            n4[s] = n_ctxs[s] as u32;
        }
        let key = (taps_base, n4, c);
        if graph_ok {
            let stream = runners[0].stream;
            let rt = runners[0].rt.clone();
            let mut slot = runners[0].graphs_ingest.remove(&key).unwrap_or_default();
            match slot.step() {
                SlotStep::Replay => slot.replay(stream)?,
                SlotStep::Capture => {
                    rt.stream_begin_capture_raw(stream, HipStreamCaptureMode::ThreadLocal)?;
                    let taped = Self::ingest_tape_batched(
                        &mut *runners, bs, taps_base, n_ctxs, &offs, m, fc_site,
                    );
                    let graph = HipRuntime::stream_end_capture_raw(&rt, stream)?;
                    taped?;
                    let exec = graph.instantiate()?;
                    runners[0].ingest_captures += 1;
                    slot.graph = Some(exec);
                    slot.replay(stream)?;
                }
                SlotStep::Eager => {
                    Self::ingest_tape_batched(
                        &mut *runners, bs, taps_base, n_ctxs, &offs, m, fc_site,
                    )?;
                }
            }
            runners[0].graphs_ingest.insert(key, slot);
        } else {
            Self::ingest_tape_batched(&mut *runners, bs, taps_base, n_ctxs, &offs, m, fc_site)?;
        }
        for s in 0..c {
            runners[s].ctx_len = (runners[s].ctx_len + n_ctxs[s]).min(DF_WINDOW);
            runners[s].kv_cursor = (runners[s].kv_cursor + n_ctxs[s]) % DF_WINDOW;
        }
        Ok(())
    }

    /// Wave 54B: the capture-safe batched ingest burst (the Wave 51B body,
    /// verbatim: taps compaction copies + quant + `dflash.fc` + hidden-norm
    /// + per-layer `attn_k`/`attn_v` + per-seq `qknorm_rope`). Every
    /// pointer, grid dim and copy size depends only on the tape key
    /// (taps_base, n_ctxs, c) plus the fixed batch/scratch planes; the
    /// per-call positions/slots are read from the fixed `bs.ing_ps` plane
    /// staged by the entry OUTSIDE the capture. Bit-identical to the eager
    /// sequence by construction (same kernels, same args, same order).
    fn ingest_tape_batched(
        runners: &mut [Dflash2Runner<'_>],
        bs: Dflash2BatchScratch,
        taps_base: u64,
        n_ctxs: &[usize],
        offs: &[usize; DF_MAX_BATCH_SEQS],
        m: usize,
        fc_site: u32,
    ) -> Result<(), RuntimeError> {
        let c = runners.len();
        let row_elems = DF_N_KV * DF_HEAD;
        for s in 0..c {
            let n = n_ctxs[s];
            if n == 0 {
                continue;
            }
            runners[0].copy_bf16(
                taps_base + (s * DF_BLOCK * DF_K_FC) as u64 * 2,
                bs.ing_taps + (offs[s] * DF_K_FC) as u64 * 2,
                n * DF_K_FC,
            )?;
        }
        runners[0].quant(bs.ing_taps, bs.ing_qi8, bs.ing_qs, DF_K_FC, m)?;
        runners[0].gemm(
            bs.ing_qi8,
            bs.ing_qs,
            &runners[0].b.fc,
            bs.cx,
            m,
            DF_K_FC,
            DF_HIDDEN,
            fc_site,
        )?;
        runners[0].normquant(bs.cx, runners[0].b.hidden_norm, bs.qi8x, bs.qsx, m)?;
        // Wave 54B: ONE packed GEMM per K/V across all DF_LAYERS
        // (out_dim = DF_LAYERS * row_elems) replaces the 2 * DF_LAYERS
        // serial per-layer GEMMs; bit-identical output cells (each cell
        // depends only on its own weight row).
        let pk_cols = DF_LAYERS * row_elems;
        let kp = AffinePlane { codes: bs.ing_kc, scales: bs.ing_ks };
        let vp = AffinePlane { codes: bs.ing_vc, scales: bs.ing_vs };
        runners[0].gemm(bs.qi8x, bs.qsx, &kp, bs.ing_kk, m, DF_HIDDEN, pk_cols, W45_NONE)?;
        runners[0].gemm(bs.qi8x, bs.qsx, &vp, bs.ing_vv, m, DF_HIDDEN, pk_cols, W45_NONE)?;
        for l in 0..DF_LAYERS {
            let k_norm = runners[0].b.layers[l].attn_k_norm;
            for s in 0..c {
                let n = n_ctxs[s];
                if n == 0 {
                    continue;
                }
                // Layer l's column slice in the packed planes: row stride
                // pk_cols elements, column offset l * row_elems.
                let kv_off = ((offs[s] * pk_cols + l * row_elems) * 2) as u64;
                let pos_p = bs.ing_ps + (s * DF_BLOCK * 4) as u64;
                let slot_p =
                    bs.ing_ps + ((DF_MAX_BATCH_SEQS * DF_BLOCK + s * DF_BLOCK) * 4) as u64;
                let mut a = KernelArgs::new();
                a.push(runners[s].s.h) // q (unused with n_q = 0)
                    .push(bs.ing_kk + kv_off)
                    .push(bs.ing_vv + kv_off)
                    .push(k_norm)
                    .push(k_norm)
                    .push(runners[s].s.cos)
                    .push(runners[s].s.sin)
                    .push(pos_p)
                    .push(slot_p)
                    .push(runners[s].s.q) // q_out (unused)
                    .push(runners[s].s.win_k[l])
                    .push(runners[s].s.win_v[l])
                    .push(DF_EPS)
                    .push(DF_WADD)
                    .push(0u32) // n_q = 0: context rows are k/v only
                    .push(DF_N_KV as u32)
                    .push(DF_WINDOW as u32)
                    .push((pk_cols / 128) as u32) // Wave 54B packed row strides (head units)
                    .push((pk_cols / 128) as u32);
                runners[s].launch(
                    runners[s].k.qknorm_rope,
                    [n as u32, (2 * DF_N_KV) as u32, 1],
                    [32, 1, 1],
                    &mut a,
                )?;
            }
        }
        Ok(())
    }

    /// Query pass: run the 5 drafter layers over the block
    /// `block_emb_dev` = [emb(anchor), emb(mask) x 7] bf16 rows at rope
    /// positions `pos_start .. pos_start + 7` (anchor at `pos_start` = the
    /// last committed token's position), append the block's K/V after the
    /// context rows, then `dflash.norm` + the AffineU2F16 draft head and the
    /// host partial reduce. Returns the 7 greedy drafted token ids from the
    /// mask rows 1..7 (the anchor row conditions but predicts nothing).
    ///
    /// Wave 32A-compatible signature: this is the conv-free greedy path.
    /// The full DFlash2 query pass (per-layer `dflash_conv` + the candidate
    /// selector) is [`Dflash2Runner::draft_7_tokens_with_anchor`].
    pub fn draft_7_tokens(
        &mut self,
        block_emb_dev: u64,
        pos_start: usize,
    ) -> Result<[u32; 7], RuntimeError> {
        // Wave 42B: hipGraph capture of the greedy draft launch sequence
        // (same contract as draft_7_tokens_with_anchor; separate tape slot).
        // Wave 44B: the block emb is staged into the fixed `s.blk` plane
        // OUTSIDE the tape, so the capture holds no caller-varying pointer
        // and the slot is captured at most once per runner.
        self.ensure_aux_streams()?;
        let graph_ok = std::env::var_os("FERRITE_NO_DRAFT_GRAPH").is_none();
        if !graph_ok {
            self.run_block(block_emb_dev, pos_start, false)?;
            return self.head_greedy();
        }
        self.stage_block_emb(block_emb_dev)?;
        self.stage_pos_and_meta(pos_start, self.ctx_len as u32, 0)?;
        match self.graphs_greedy.step() {
            SlotStep::Replay => self.graphs_greedy.replay(self.stream)?,
            SlotStep::Capture => {
                self.rt
                    .stream_begin_capture_raw(self.stream, HipStreamCaptureMode::ThreadLocal)?;
                let taped = self.greedy_tape();
                let graph = HipRuntime::stream_end_capture_raw(&self.rt, self.stream)?;
                taped?;
                let exec = graph.instantiate()?;
                self.graphs_greedy.graph = Some(exec);
                self.graph_captures += 1;
                self.graphs_greedy.replay(self.stream)?;
            }
            SlotStep::Eager => self.greedy_tape()?,
        }
        self.greedy_reduce()
    }

    /// Wave 42B: the capturable greedy draft sequence (block pass + head
    /// argmax + GPU fold); the host fold reduce stays outside the tape.
    /// Wave 44B: reads the block emb from the fixed `s.blk` staging plane.
    fn greedy_tape(&mut self) -> Result<(), RuntimeError> {
        self.run_block_launches(self.s.blk, false)?;
        self.greedy_launches()
    }

    /// Wave 88: asynchronously launch the full DFlash2 query pass (`graphs_anchor`
    /// HIP graph replay or ungraphed fallback + 28 B pinned D2H of `sel_out`)
    /// onto `self.stream` without synchronizing. Complete with
    /// [`Dflash2Runner::finish_draft_7_tokens`].
    pub fn launch_draft_7_tokens_with_anchor_async(
        &mut self,
        block_emb_dev: u64,
        pos_start: usize,
        anchor_token: u32,
    ) -> Result<(), RuntimeError> {
        if self.pending_draft.is_some() {
            return Err(RuntimeError::Geometry(
                "draft already in flight; call finish_draft_7_tokens first".into(),
            ));
        }
        // Wave 42B: hipGraph capture of the draft launch sequence. Every
        // per-call dynamic input (positions/slots, ctx_len, anchor) crosses
        // H2D OUTSIDE the tape into fixed VRAM; a replay is ONE
        // hipGraphLaunch instead of ~60 enqueues. Capture is deferred to the
        // SECOND call per block-emb pointer (one-shot drafts never pay the
        // capture penalty). `FERRITE_NO_DRAFT_GRAPH=1` keeps the uncaptured
        // reference path (the bit-exactness source).
        self.ensure_aux_streams()?;
        if self.use_draft_vocab {
            self.note_context_token(anchor_token);
            self.stage_draft_vocab()?;
        }
        let t0 = Instant::now();
        let graph_ok = std::env::var_os("FERRITE_NO_DRAFT_GRAPH").is_none();
        if !graph_ok {
            self.run_block(block_emb_dev, pos_start, true)?;
            if self.probe {
                self.rt.stream_synchronize(self.stream)?;
                self.stage_ms = [0.0; 6];
                self.stage_ms[0] = t0.elapsed().as_secs_f64() * 1e3;
            }
            let head_t0 = self.head_selected_async(anchor_token)?;
            self.pending_draft = Some(PendingDraft {
                is_graphed: false,
                t0: self.probe.then_some(head_t0),
            });
            return Ok(());
        }
        self.stage_block_emb(block_emb_dev)?;
        self.stage_pos_and_meta(pos_start, self.ctx_len as u32, anchor_token as u32)?;
        match self.graphs_anchor.step() {
            SlotStep::Replay => self.graphs_anchor.replay(self.stream)?,
            SlotStep::Capture => {
                self.rt
                    .stream_begin_capture_raw(self.stream, HipStreamCaptureMode::ThreadLocal)?;
                let taped = self.draft_tape();
                let graph = HipRuntime::stream_end_capture_raw(&self.rt, self.stream)?;
                taped?;
                let exec = graph.instantiate()?;
                self.graphs_anchor.graph = Some(exec);
                self.graph_captures += 1;
                self.graphs_anchor.replay(self.stream)?;
            }
            SlotStep::Eager => self.draft_tape()?,
        }
        // Wave 57B: the drafted-id readback lands in pinned staging (a
        // pageable D2H behaves as an implicit stream wait; finish_draft_7_tokens
        // syncs before reading out).
        let ptr = self.draft_pin_ptr()?;
        self.d2h(
            unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(128), 7 * 4) },
            self.s.sel_out,
        )?;
        self.pending_draft = Some(PendingDraft {
            is_graphed: true,
            t0: self.probe.then_some(t0),
        });
        Ok(())
    }

    /// Wave 88: synchronize `self.stream` and read the 7 drafted token IDs from
    /// the pinned host buffer for an async draft queued by
    /// [`Dflash2Runner::launch_draft_7_tokens_with_anchor_async`].
    pub fn finish_draft_7_tokens(&mut self) -> Result<[u32; 7], RuntimeError> {
        let pending = self.pending_draft.take().ok_or_else(|| {
            RuntimeError::Geometry("finish_draft_7_tokens called without active launch".into())
        })?;
        self.rt.stream_synchronize(self.stream)?;
        let ptr = self.draft_pin_ptr()?;
        let mut out = [0i32; 7];
        unsafe {
            std::ptr::copy_nonoverlapping((ptr as *const i32).add(128 / 4), out.as_mut_ptr(), 7);
        }
        if let Some(t0) = pending.t0 {
            if pending.is_graphed {
                self.stage_ms = [0.0; 6];
                self.stage_ms[0] = t0.elapsed().as_secs_f64() * 1e3;
            } else {
                self.stage_ms[5] = t0.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(out.map(|t| t.max(0) as u32))
    }

    /// Wave 33B — the full DFlash2 query pass: the per-layer `dflash_conv`
    /// (prepare + finish around attention and around the FFN, all 5 layers)
    /// and the candidate reranker (`top_k(draft_head)` + `hidden_projection`
    /// + the greedy `dflash_select` walk from `anchor_token`, the last
    /// committed token). Returns the 7 selected drafted token ids.
    pub fn draft_7_tokens_with_anchor(
        &mut self,
        block_emb_dev: u64,
        pos_start: usize,
        anchor_token: u32,
    ) -> Result<[u32; 7], RuntimeError> {
        self.launch_draft_7_tokens_with_anchor_async(block_emb_dev, pos_start, anchor_token)?;
        self.finish_draft_7_tokens()
    }

    /// Wave 42B: the capturable C = 1 draft sequence (no host I/O, no syncs).
    /// Wave 44B: reads the block emb from the fixed `s.blk` staging plane.
    fn draft_tape(&mut self) -> Result<(), RuntimeError> {
        self.run_block_launches(self.s.blk, true)?;
        let mut t = Instant::now();
        self.head_launches(false, &mut t)
    }

    /// Attach the Wave 39A batch-draft staging planes (carved from a
    /// [`DF_BATCH_SCRATCH_CAP`] buffer the caller keeps alive). Only
    /// `runners[0]` of a batch needs the attach.
    pub fn set_batch_scratch(&mut self, batch: Dflash2BatchScratch) {
        self.batch = Some(batch);
        // Wave 54B: the packed attn planes live in the batch scratch; a new
        // batch scratch needs repacking before the next ingest.
        self.ing_pack_done = false;
    }

    /// Wave 40B: enable per-stage timing probes on this runner's draft
    /// entry points (results land in `stage_ms`).
    pub fn set_stage_probe(&mut self, on: bool) {
        self.probe = on;
    }

    /// Wave 39A — draft 7 tokens for C = 1..=4 sequences in one batched
    /// pipeline with ONE D2H + sync (instead of C sync-separated drafts).
    ///
    /// Stage A runs each sequence's 5-layer block pass on its own window
    /// (per-sequence kernels, all async on the shared stream) and gathers
    /// the C * 7 final-normed mask rows into the batch `sel_h` plane
    /// (112 KiB, L2-resident). Stage B scores all C * 7 rows with the
    /// per-sequence draft-head kernel launched once per sequence into
    /// slices of the batch part planes, merges + reranks the candidates in
    /// single launches (grid rows = C * 7), projects `hidden_projection`
    /// per sequence, walks C independent selector chains in one launch,
    /// and reads all C * 7 drafted ids back in one D2H +
    /// `stream_synchronize`. A single wide batched-head launch
    /// (`ferrite_dflash_draft_head_u2_topk_r4_batch`, kept as the A/B control)
    /// was measured SLOWER on this chip: the head is occupancy/latency-
    /// bound, not weight-bandwidth-bound, so halving the weight passes
    /// loses to the per-sequence kernel's scheduling granularity.
    ///
    /// Every per-row result is BIT-identical to the matching
    /// [`Dflash2Runner::draft_7_tokens_with_anchor`] call: the batched
    /// kernels preserve the per-(vocab row, token row) accumulation order,
    /// and the merge / rerank / projection / walk launches are per-row
    /// kernels with a wider grid. `C == 1` delegates directly with zero
    /// overhead.
    pub fn draft_7_tokens_batch_with_anchors(
        runners: &mut [Dflash2Runner<'_>],
        block_embs: &[u64],
        pos_starts: &[usize],
        anchors: &[u32],
    ) -> Result<Vec<[u32; 7]>, RuntimeError> {
        let c = runners.len();
        if c == 0 || c > DF_MAX_BATCH_SEQS {
            return Err(RuntimeError::Geometry(format!(
                "batch c = {c} not in 1..={DF_MAX_BATCH_SEQS}"
            )));
        }
        if block_embs.len() != c || pos_starts.len() != c || anchors.len() != c {
            return Err(RuntimeError::Geometry(format!(
                "batch args: {c} runners vs {} embs / {} positions / {} anchors",
                block_embs.len(),
                pos_starts.len(),
                anchors.len()
            )));
        }
        if c == 1 {
            return Ok(vec![runners[0]
                .draft_7_tokens_with_anchor(block_embs[0], pos_starts[0], anchors[0])?]);
        }
        // Wave 46A: production default — the first batch draft (c >= 2,
        // T >= 16) routes the trunk through the EXACT INT8 WMMA twin at
        // W45_BATCH_MASK (Wave 45B: trunk 1.78x, total draft 1.24x at
        // C=4), BEFORE the draft tapes capture. Disarmed by any explicit
        // set_wmma_trunk; C = 1 stays on the faster scalar T=8 path.
        if std::mem::take(&mut runners[0].wmma_auto) {
            runners[0].wmma_fn = Some(runners[0].k.w45_wmma);
            // Wave 52B: bit 5 (W45_FC) additionally routes the batched
            // ingest dflash.fc GEMM through the WMMA twin.
            runners[0].wmma_mask = W45_BATCH_MASK | (1u32 << W45_FC);
        }
        let bs = runners[0]
            .batch
            .ok_or_else(|| RuntimeError::Bindings("batch scratch not attached".into()))?;
        for r in runners[1..].iter() {
            if r.stream != runners[0].stream {
                return Err(RuntimeError::Geometry("batch runners share one stream".into()));
            }
        }
        let n_rows = c * (DF_BLOCK - 1);
        // Wave 42B: stage every pageable per-call input OUTSIDE the tape
        // (positions/slots, meta scalars, anchors), then replay the fixed-
        // pointer launch sequence through a captured hipGraph (same contract
        // as the C = 1 draft graph; `FERRITE_NO_DRAFT_GRAPH=1` keeps the
        // uncaptured reference path). Wave 44B: the per-sequence block-emb
        // gathers moved OUT of the tape into stage_batch too, so the slot is
        // keyed by c alone and captured at most once per runner pair.
        Self::stage_batch(runners, block_embs, pos_starts)?;
        if runners[0].use_draft_vocab {
            for &anch in anchors {
                runners[0].note_context_token(anch);
            }
            runners[0].stage_draft_vocab()?;
        }
        let anchors_i32: Vec<i32> = anchors.iter().map(|a| *a as i32).collect();
        // Wave 57B: pinned anchors H2D (see `draft_pin`, byte offset 96).
        {
            let ptr = runners[0].draft_pin_ptr()? as *mut i32;
            unsafe {
                std::ptr::copy_nonoverlapping(anchors_i32.as_ptr(), ptr.add(96 / 4), c);
            }
            let src =
                unsafe { std::slice::from_raw_parts(ptr.add(96 / 4) as *const u8, c * 4) };
            runners[0].h2d(bs.anchors, src)?;
        }
        let graph_ok = std::env::var_os("FERRITE_NO_DRAFT_GRAPH").is_none();
        let t_all = Instant::now();
        let mut tprobe = Instant::now();
        if graph_ok {
            let stream = runners[0].stream;
            let rt = runners[0].rt.clone();
            match runners[0].graphs_batch[c].step() {
                SlotStep::Replay => runners[0].graphs_batch[c].replay(stream)?,
                SlotStep::Capture => {
                    rt.stream_begin_capture_raw(stream, HipStreamCaptureMode::ThreadLocal)?;
                    let mut t0 = Instant::now();
                    let taped = Self::draft_batch_tape(runners, false, &mut t0);
                    let graph = HipRuntime::stream_end_capture_raw(&rt, stream)?;
                    taped?;
                    let exec = graph.instantiate()?;
                    runners[0].graph_captures += 1;
                    runners[0].graphs_batch[c].graph = Some(exec);
                    runners[0].graphs_batch[c].replay(stream)?;
                }
                SlotStep::Eager => {
                    let probe = runners[0].probe;
                    Self::draft_batch_tape(runners, probe, &mut tprobe)?;
                }
            }
        } else {
            let probe = runners[0].probe;
            Self::draft_batch_tape(runners, probe, &mut tprobe)?;
        }
        let mut out = vec![0i32; n_rows];
        // Wave 57B: pinned drafted-id readback (see `draft_pin`).
        {
            let ptr = runners[0].draft_pin_ptr()?;
            runners[0].d2h(
                unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(128), n_rows * 4) },
                bs.sel_out,
            )?;
            runners[0]
                .rt
                .stream_synchronize(runners[0].stream)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (ptr as *const i32).add(128 / 4),
                    out.as_mut_ptr(),
                    n_rows,
                )
            };
        }
        if runners[0].probe {
            if graph_ok {
                runners[0].stage_ms = [0.0; 6];
                runners[0].stage_ms[0] = t_all.elapsed().as_secs_f64() * 1e3;
            } else {
                runners[0].stage_ms[5] = tprobe.elapsed().as_secs_f64() * 1e3;
            }
        }
        Ok(out
            .chunks(7)
            .map(|ch| {
                let mut ids = [0u32; 7];
                ids.copy_from_slice(&ch.iter().map(|t| (*t).max(0) as u32).collect::<Vec<u32>>());
                ids
            })
            .collect())
    }

    /// Wave 42B: the capturable batched draft launch sequence (Stage A block
    /// pass + sel_h gather + Stage B head + merge + rerank + hidden_projection
    /// + selector walks). Every pointer is fixed; positions/slots/meta/anchors
    /// are read from device planes staged by the entry OUTSIDE the tape.
    /// `probe` keeps the Wave 40B per-stage syncs for the reference path
    /// (capture passes false).
    fn draft_batch_tape(
        runners: &mut [Dflash2Runner<'_>],
        probe: bool,
        tprobe: &mut Instant,
    ) -> Result<(), RuntimeError> {
        let c = runners.len();
        let bs = runners[0]
            .batch
            .ok_or_else(|| RuntimeError::Bindings("batch scratch not attached".into()))?;
        let n_rows = c * (DF_BLOCK - 1);
        let row_bf = DF_HIDDEN * 2;

        // Stage A (Wave 40B): ONE batched 5-layer block pass over the
        // contiguous [C * 8, ...] trunk planes + ONE gather of the C * 7
        // final mask rows into the batch sel_h plane. Wave 44B: the block-emb
        // rows were already gathered into bs.bx by stage_batch OUTSIDE the
        // tape, so this launch sequence is fully fixed-pointer.
        Self::run_block_batched(runners)?;
        {
            let mut srcs: Vec<u64> = Vec::with_capacity(c);
            let mut dsts: Vec<u64> = Vec::with_capacity(c);
            for s in 0..c {
                srcs.push(runners[s].s.h + row_bf as u64);
                dsts.push(bs.sel_h + (s * 7 * row_bf) as u64);
            }
            let stream = runners[0].stream;
            let copy = runners[0].k.copy_bf16;
            for s in 0..c {
                let mut a = KernelArgs::new();
                a.push(srcs[s]).push(dsts[s]).push((7 * DF_HIDDEN) as u32);
                launch_kernel(
                    copy,
                    [(((7 * DF_HIDDEN) / 8 + 255) / 256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut a,
                )?;
            }
        }
        if probe {
            let st = runners[0].stream;
            runners[0].rt.stream_synchronize(st)?;
            runners[0].stage_ms = [0.0; 6];
            runners[0].stage_ms[0] = tprobe.elapsed().as_secs_f64() * 1e3;
            *tprobe = Instant::now();
        }

        // Stage B: the draft head scored over all C * 7 rows. Wave 39A/40B
        // A/B kept the per-sequence launches (the old 29.7 KiB-LDS batched
        // head lost on occupancy; the Wave 48B 14-row batch14 variant lost
        // too — the head is ALU-bound on the u2 unpack ladder, not
        // weight-bandwidth-bound). Wave 48B re-bodies the batched head as the
        // routed body over grid.y token-row windows (grid
        // (DF_N_TOPK_CHUNKS, ceil(n_rows/7))): bit-identical partials with 4x
        // fewer launches and one fixed launch sequence for the hipGraph tape.
        // Routing default flips only on the adjacent A/B win
        // (ferrite_dflash_draft_head_u2_topk_r4_batch micro, keep-only-winners);
        // FERRITE_BATCH_HEAD=0/1 forces either side for the A/B.
        let (rt, stream, k, b) = (
            runners[0].rt.clone(),
            runners[0].stream,
            runners[0].k,
            &runners[0].b,
        );
        let use_batch_head = std::env::var_os("FERRITE_BATCH_HEAD")
            .map(|v| v != "0")
            .unwrap_or(BATCH_HEAD_PROMOTED);
        let use_draft_vocab = runners[0].use_draft_vocab;
        let (nch, use_cmax) = if use_draft_vocab {
            let n_listed = runners[0]
                .draft_vocab
                .as_ref()
                .map_or(28_096, |dv| dv.n_listed()) as u32;
            let nch = n_listed.div_ceil(16);
            let vocab_ids_dev = runners[0].s.draft_vocab_ids;
            let use_cmax = use_batch_head;
            let n_rows_arg = if use_cmax {
                (n_rows as u32) | 0x8000_0000u32
            } else {
                n_rows as u32
            };
            if use_batch_head {
                let mut a = KernelArgs::new();
                a.push(bs.sel_h)
                    .push(b.draft_head.codes)
                    .push(b.draft_head.scales)
                    .push(b.draft_head.zeros)
                    .push(vocab_ids_dev)
                    .push(bs.part_val)
                    .push(bs.part_id)
                    .push(DF_HIDDEN as u32)
                    .push(n_listed)
                    .push(n_rows_arg)
                    .push(c as u32);
                launch_kernel(
                    k.draft_head_topk_batch_listed,
                    [nch, 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut a,
                )?;
            } else {
                let part_row_b = (nch as usize * DF_TOPK_PW * 4) as u64;
                for s in 0..c {
                    let mut a = KernelArgs::new();
                    a.push(bs.sel_h + (s * 7 * row_bf) as u64)
                        .push(b.draft_head.codes)
                        .push(b.draft_head.scales)
                        .push(b.draft_head.zeros)
                        .push(vocab_ids_dev)
                        .push(bs.part_val + (s * 7) as u64 * part_row_b)
                        .push(bs.part_id + (s * 7) as u64 * part_row_b)
                        .push(DF_HIDDEN as u32)
                        .push(n_listed)
                        .push((DF_BLOCK - 1) as u32);
                    launch_kernel(
                        k.draft_head_topk_listed,
                        [nch, 1, 1],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut a,
                    )?;
                }
            }
            (nch, use_cmax)
        } else {
            let part_row_b = (DF_N_TOPK_CHUNKS * DF_TOPK_PW * 4) as u64; // bytes/row
            let use_cmax = use_batch_head && runners[0].head_wmma.is_none();
            let n_rows_arg = if use_cmax { (n_rows as u32) | 0x8000_0000u32 } else { n_rows as u32 };
            if use_batch_head {
                let mut a = KernelArgs::new();
                a.push(bs.sel_h)
                    .push(b.draft_head.codes)
                    .push(b.draft_head.scales)
                    .push(b.draft_head.zeros)
                    .push(bs.part_val)
                    .push(bs.part_id)
                    .push(DF_HIDDEN as u32)
                    .push(DF_VOCAB as u32)
                    .push(n_rows_arg)
                    .push(c as u32);
                match runners[0].head_wmma {
                    Some(f) => {
                        // Wave 52B: WMMA twin (same ABI; 16-row windows).
                        launch_kernel(
                            f,
                            [
                                DF_N_TOPK_CHUNKS as u32,
                                ((n_rows + 15) / 16) as u32,
                                1,
                            ],
                            [256, 1, 1],
                            0,
                            stream,
                            &mut a,
                        )?;
                    }
                    None => launch_kernel(
                        k.draft_head_topk_batch,
                        [
                            DF_N_TOPK_CHUNKS as u32,
                            // Wave 53B: the single-weight-pass dual-tile body
                            // covers rows 0..31 in ONE workgroup (was
                            // ceil(n_rows/16) windows streaming the u2 head
                            // once per window).
                            1u32,
                            1,
                        ],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut a,
                    )?,
                }
            } else {
                for s in 0..c {
                    let mut a = KernelArgs::new();
                    a.push(bs.sel_h + (s * 7 * row_bf) as u64)
                        .push(b.draft_head.codes)
                        .push(b.draft_head.scales)
                        .push(b.draft_head.zeros)
                        .push(bs.part_val + (s * 7) as u64 * part_row_b)
                        .push(bs.part_id + (s * 7) as u64 * part_row_b)
                        .push(DF_HIDDEN as u32)
                        .push(DF_VOCAB as u32)
                        .push((DF_BLOCK - 1) as u32);
                    launch_kernel(
                        k.draft_head_topk,
                        [DF_N_TOPK_CHUNKS as u32, 1, 1],
                        [256, 1, 1],
                        0,
                        stream,
                        &mut a,
                    )?;
                }
            }
            (DF_N_TOPK_CHUNKS as u32, use_cmax)
        };
        if probe {
            rt.stream_synchronize(stream)?;
            runners[0].stage_ms[1] = tprobe.elapsed().as_secs_f64() * 1e3;
            *tprobe = Instant::now();
        }

        // Global merge + optional DraftHeadQ2 rerank: per-row kernels, so
        // the batched grid is bit-identical to C per-sequence launches.
        let rerank_on = b.lm_head.is_some();
        let out_k: u32 = if rerank_on { DF_RERANK_R as u32 } else { DF_SEL_K as u32 };
        let pw = DF_TOPK_PW as u32;
        let pw_s1 = if use_cmax {
            pw | 0x8000_0000u32 | if use_draft_vocab { 0x4000_0000u32 } else { 0u32 }
        } else {
            pw
        };
        let part_id_s1 = if use_cmax && use_draft_vocab {
            runners[0].s.draft_vocab_ids
        } else {
            bs.part_id
        };
        // Wave 66C: ballot topk_merge makes G=4 two-stage (0.109 ms) the C=4 winner
        // vs G=8 (0.122 ms), single-stage (0.127 ms), and Wave 61B (0.341 ms).
        let ts = std::env::var_os("FERRITE_MERGE_TS")
            .map(|v| v != "0")
            .unwrap_or(true);
        if ts {
            const G: u32 = 4u32;
            let span = nch.div_ceil(G);
            let mut m1 = KernelArgs::new();
            m1.push(bs.part_val)
                .push(part_id_s1)
                .push(bs.stage_val)
                .push(bs.stage_id)
                .push(nch)
                .push(0u32)
                .push(span)
                .push(out_k)
                .push(pw_s1);
            launch_kernel(k.topk_merge, [n_rows as u32, G, 1], [256, 1, 1], 0, stream, &mut m1)?;
            let mut m2 = KernelArgs::new();
            m2.push(bs.stage_val)
                .push(bs.stage_id)
                .push(bs.cand_val)
                .push(bs.cand_id)
                .push(G)
                .push(0u32)
                .push(G)
                .push(out_k)
                .push(out_k);
            launch_kernel(k.topk_merge, [n_rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut m2)?;
        } else {
            let mut m = KernelArgs::new();
            m.push(bs.part_val)
                .push(part_id_s1)
                .push(bs.cand_val)
                .push(bs.cand_id)
                .push(nch)
                .push(0u32)
                .push(nch)
                .push(out_k)
                .push(pw_s1);
            launch_kernel(k.topk_merge, [n_rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut m)?;
        }
        if probe {
            rt.stream_synchronize(stream)?;
            runners[0].stage_ms[2] = tprobe.elapsed().as_secs_f64() * 1e3;
            *tprobe = Instant::now();
        }
        if let Some(lm) = b.lm_head {
            let mut rr = KernelArgs::new();
            rr.push(bs.sel_h)
                .push(lm.codes)
                .push(lm.scales)
                .push(bs.cand_val)
                .push(bs.cand_id)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(DF_SEL_K as u32);
            launch_kernel(k.rerank, [n_rows as u32, 1, 1], [1024, 1, 1], 0, stream, &mut rr)?;
        }
        if probe {
            rt.stream_synchronize(stream)?;
            runners[0].stage_ms[3] = tprobe.elapsed().as_secs_f64() * 1e3;
            *tprobe = Instant::now();
        }

        // hidden_projection for all C * 7 mask rows in ONE batched pass.
        runners[0].bf16_gemm_batched(
            bs.sel_h,
            b.sel_proj,
            bs.hp,
            DF_HIDDEN,
            DF_SEL_RANK,
            DF_BLOCK - 1,
            c,
        )?;

        // C independent selector walks in ONE launch (anchors read from the
        // bs.anchors plane staged by the entry).
        let mut sel = KernelArgs::new();
        sel.push(bs.cand_id)
            .push(bs.cand_val)
            .push(bs.hp)
            .push(bs.anchors)
            .push(b.sel_pred)
            .push(b.sel_succ)
            .push(bs.sel_out)
            .push((DF_BLOCK - 1) as u32)
            .push(DF_SEL_K as u32)
            .push(DF_SEL_RANK as u32)
            .push(DF_VOCAB as u32);
        launch_kernel(k.select_seqs, [c as u32, 1, 1], [256, 1, 1], 0, stream, &mut sel)?;
        if probe {
            rt.stream_synchronize(stream)?;
            runners[0].stage_ms[4] = tprobe.elapsed().as_secs_f64() * 1e3;
            *tprobe = Instant::now();
        }
        Ok(())
    }

    /// Wave 42B: batch staging OUTSIDE the hipGraph tape — bounds checks,
    /// window compaction, the per-sequence block-emb gathers into the fixed
    /// `bs.bx` plane (Wave 44B), and the pageable H2Ds (block positions/slots
    /// and the device-read meta scalars). The captured tape only replays the
    /// fixed-pointer launches that read these planes.
    fn stage_batch(
        runners: &mut [Dflash2Runner<'_>],
        block_embs: &[u64],
        pos_starts: &[usize],
    ) -> Result<(), RuntimeError> {
        let row_bf = (DF_BLOCK * DF_HIDDEN * 2) as u64;
        let bs = runners[0]
            .batch
            .ok_or_else(|| RuntimeError::Bindings("batch scratch not attached".into()))?;
        for (s, r) in runners.iter_mut().enumerate() {
            r.stage_positions(pos_starts[s])?;
            r.stage_meta(r.ctx_len as u32, 0)?;
            r.copy_bf16(block_embs[s], bs.bx + s as u64 * row_bf, DF_BLOCK * DF_HIDDEN)?;
        }
        Ok(())
    }

    /// Wave 40B — the 5 drafter layers + `dflash.norm` over ALL C sequences
    /// in one batched pipeline. Every row-local kernel (norms, quants, the
    /// affine/bf16 GEMMs, the conv halves) runs once over the contiguous
    /// [C * 8, ...] planes in `bs`, so every weight matrix streams from
    /// VRAM ONCE for all sequences instead of once per sequence; only the
    /// per-sequence qknorm+RoPE and causal attention (own sliding window,
    /// own positions) run per sequence. Every output row is BIT-identical
    /// to the matching [`Self::run_block`] call: the batched GEMMs replay
    /// the identical per-(row, token) step order.
    fn run_block_batched(runners: &mut [Dflash2Runner<'_>]) -> Result<(), RuntimeError> {
        let c = runners.len();
        let bs = runners[0]
            .batch
            .ok_or_else(|| RuntimeError::Bindings("batch scratch not attached".into()))?;
        let row_kv = (DF_BLOCK * DF_N_KV * DF_HEAD * 2) as u64;
        let row_bf = (DF_BLOCK * DF_HIDDEN * 2) as u64;
        // Wave 44B: window compaction, positions, meta AND the per-sequence
        // block-emb gathers into bs.bx were staged by `stage_batch` OUTSIDE
        // the graph tape; only fixed-pointer launches remain here.
        let rows = c * DF_BLOCK;
        let stream = runners[0].stream;
        let k = runners[0].k;
        const CONV_FINISH_OFF: u64 = (DF_CONV_TAPS * DF_HIDDEN * 2) as u64;
        const COEF_FINISH_OFF: u32 = (DF_CONV_TAPS * DF_CONV_NG) as u32;

        // x alternates between the batch bx/cx planes (cx is dead after each
        // conv-prepare launch consumed its fused qi8 output, exactly like
        // run_block's s.c).
        let mut x_src = bs.bx;
        for l in 0..DF_LAYERS {
            let lay = runners[0].b.layers[l];
            // attention half (l > 0 already had attn_norm fused into prior ffn conv_finish)
            if l == 0 {
                let mut a = KernelArgs::new();
                a.push(x_src).push(lay.attn_norm).push(bs.hx).push(DF_EPS).push(DF_WADD).push(DF_HIDDEN as u32);
                launch_kernel(k.rmsnorm, [rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
            }
            runners[0].bf16_gemm_batched(bs.hx, lay.attn_conv_proj, bs.coefx, DF_HIDDEN, DF_CONV_COEF, DF_BLOCK, c)?;
            if let Some(f) = runners[0].w90_conv_kernel("ferrite_w90_dflash_conv_had_quant_i8") {
                runners[0].launch_w90_conv_had_quant(
                    f,
                    bs.hx,
                    bs.coefx,
                    lay.attn_conv_base,
                    bs.qi8x,
                    bs.qsx,
                    rows,
                )?;
            } else {
                let mut a = KernelArgs::new();
                a.push(bs.hx).push(bs.coefx).push(lay.attn_conv_base).push(0u64).push(0u64)
                    .push(bs.qi8x).push(bs.qsx)
                    .push(DF_CONV_COEF as u32).push(0u32).push(DF_CONV_NG as u32).push(DF_BLOCK as u32)
                    .push(0u64).push(0u64).push(DF_EPS).push(DF_WADD);
                launch_kernel(k.conv, [rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
            }
            runners[0].gemm_res(bs.qi8x, bs.qsx, &lay.attn_q, bs.qx, DF_HIDDEN, DF_N_Q * DF_HEAD, 0, c, W45_Q)?;
            {
                // One launch computes K and V (Wave 28B split-output fusion),
                // batched over C chunks.
                let dk = DF_N_KV * DF_HEAD;
                if !runners[0].gemm_wmma(
                    W45_KV,
                    bs.qi8x,
                    bs.qsx,
                    &lay.attn_k,
                    bs.kx,
                    DF_HIDDEN,
                    2 * dk,
                    0,
                    8 * c,
                    Some((&lay.attn_v, bs.vx, dk)),
                )? {
                    // Scalar twin (Wave 28B split-output fusion).
                let mut a = KernelArgs::new();
                a.push(bs.qi8x).push(bs.qsx)
                    .push(lay.attn_k.codes).push(lay.attn_k.scales).push(bs.kx)
                    .push(DF_HIDDEN as u32).push((2 * dk) as u32).push(8u32).push(0u64)
                    .push(lay.attn_v.codes).push(lay.attn_v.scales).push(bs.vx)
                    .push(dk as u32).push(c as u32);
                launch_kernel(
                    k.affine_gemm_t8,
                    [((2 * dk + 7) / 8) as u32, 1, 1],
                    [256, 1, 1],
                    8 * DF_HIDDEN,
                    stream,
                    &mut a,
                )?;
                }
            }
            // Per-sequence q/k norm + RoPE + window store, then causal
            // attention over each sequence's own window (own positions and
            // ctx_len).
            for s in 0..c {
                let r = &runners[s];
                let (qs, ks, vs) = (
                    bs.qx + s as u64 * row_bf,
                    bs.kx + s as u64 * row_kv,
                    bs.vx + s as u64 * row_kv,
                );
                let mut a = KernelArgs::new();
                a.push(qs).push(ks).push(vs)
                    .push(lay.attn_q_norm).push(lay.attn_k_norm)
                    .push(r.s.cos).push(r.s.sin).push(r.s.pos).push(r.s.slot)
                    .push(qs) // q_out in place
                    .push(r.s.win_k[l]).push(r.s.win_v[l])
                    .push(DF_EPS).push(DF_WADD)
                    .push(DF_N_Q as u32).push(DF_N_KV as u32).push((DF_WINDOW + DF_BLOCK) as u32)
                    .push(0u32).push(0u32); // Wave 54B: default k/v strides
                launch_kernel(k.qknorm_rope, [DF_BLOCK as u32, (DF_N_Q + 2 * DF_N_KV) as u32, 1], [32, 1, 1], 0, stream, &mut a)?;
                if let Some((f_split, f_comb)) = runners[0].splitkv_kernels() {
                    runners[0].launch_attn_splitkv(
                        stream,
                        f_split,
                        f_comb,
                        qs,
                        r.s.win_k[l],
                        r.s.win_v[l],
                        r.s.meta,
                        bs.ai8x + s as u64 * (DF_BLOCK * DF_HIDDEN) as u64,
                        bs.asx + s as u64 * (DF_BLOCK * (DF_HIDDEN / 128) * 4) as u64,
                        0u64,
                        DF_BLOCK,
                        3,
                    )?;
                } else {
                    let (attn_fn, attn_grid, attn_block) = runners[0].attn_launch();
                    let mut a = KernelArgs::new();
                    a.push(qs).push(r.s.win_k[l]).push(r.s.win_v[l]).push(bs.attnx + s as u64 * row_bf)
                        .push(DF_ATTN_SCALE).push(r.s.meta).push((DF_BLOCK as u32) | 0x4000_0000u32)
                        .push(DF_N_Q as u32).push(DF_N_KV as u32);
                    launch_kernel(attn_fn, attn_grid, attn_block, 0, stream, &mut a)?;
                    // Per-sequence quant of the attention output into the
                    // contiguous ai8x slice (fwht_quant is row-local).
                    let mut a = KernelArgs::new();
                    a.push(bs.attnx + s as u64 * row_bf).push(bs.ai8x + s as u64 * (DF_BLOCK * DF_HIDDEN) as u64)
                        .push(bs.asx + s as u64 * (DF_BLOCK * (DF_HIDDEN / 128) * 4) as u64)
                        .push(DF_HIDDEN as u32);
                    launch_kernel(k.fwht_quant, [DF_BLOCK as u32, (DF_HIDDEN / 128 / 16) as u32, 1], [512, 1, 1], 0, stream, &mut a)?;
                }
            }
            runners[0].gemm_res(bs.ai8x, bs.asx, &lay.attn_output, bs.ox, DF_HIDDEN, DF_HIDDEN, 0, c, W45_O)?;
            if let Some(f) = runners[0].w90_conv_kernel("ferrite_w90_dflash_conv_add_rmsnorm") {
                runners[0].launch_w90_conv_add_rmsnorm(
                    f,
                    bs.ox,
                    bs.coefx,
                    lay.attn_conv_base + CONV_FINISH_OFF,
                    x_src,
                    lay.ffn_norm,
                    bs.cx,
                    bs.hx,
                    rows,
                )?;
                x_src = bs.cx;
            } else {
                let mut a = KernelArgs::new();
                a.push(bs.ox).push(bs.coefx).push(lay.attn_conv_base + CONV_FINISH_OFF)
                    .push(bs.cx).push(x_src).push(0u64).push(0u64)
                    .push(DF_CONV_COEF as u32).push(COEF_FINISH_OFF).push(DF_CONV_NG as u32).push(DF_BLOCK as u32)
                    .push(lay.ffn_norm).push(bs.hx).push(DF_EPS).push(DF_WADD);
                launch_kernel(k.conv, [rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
                x_src = bs.cx;
            }

            // feed-forward half (ffn_norm fused into attn conv_finish above)
            runners[0].bf16_gemm_batched(bs.hx, lay.ffn_conv_proj, bs.coefx, DF_HIDDEN, DF_CONV_COEF, DF_BLOCK, c)?;
            if let Some(f) = runners[0].w90_conv_kernel("ferrite_w90_dflash_conv_had_quant_i8") {
                runners[0].launch_w90_conv_had_quant(
                    f,
                    bs.hx,
                    bs.coefx,
                    lay.ffn_conv_base,
                    bs.qi8x,
                    bs.qsx,
                    rows,
                )?;
            } else {
                let mut a = KernelArgs::new();
                a.push(bs.hx).push(bs.coefx).push(lay.ffn_conv_base).push(0u64).push(0u64)
                    .push(bs.qi8x).push(bs.qsx)
                    .push(DF_CONV_COEF as u32).push(0u32).push(DF_CONV_NG as u32).push(DF_BLOCK as u32)
                    .push(0u64).push(0u64).push(DF_EPS).push(DF_WADD);
                launch_kernel(k.conv, [rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
            }
            runners[0].gemm_res(bs.qi8x, bs.qsx, &lay.ffn_gate_up, bs.gux, DF_HIDDEN, 2 * DF_N_FF, 0, c, W45_GU)?;
            {
                let mut a = KernelArgs::new();
                a.push(bs.gux).push(bs.fi8x).push(bs.fsx).push(DF_N_FF as u32);
                launch_kernel(k.swiglu_quant, [rows as u32, (DF_N_FF / 2048) as u32, 1], [512, 1, 1], 0, stream, &mut a)?;
            }
            runners[0].gemm_res(bs.fi8x, bs.fsx, &lay.ffn_down, bs.ox, DF_N_FF, DF_HIDDEN, 0, c, W45_DN)?;
            {
                let (nxt_w, nxt_o) = if l + 1 < DF_LAYERS {
                    (runners[0].b.layers[l + 1].attn_norm, bs.hx)
                } else {
                    (0u64, 0u64)
                };
                if let Some(f) = runners[0].w90_conv_kernel("ferrite_w90_dflash_conv_add_rmsnorm") {
                    runners[0].launch_w90_conv_add_rmsnorm(
                        f,
                        bs.ox,
                        bs.coefx,
                        lay.ffn_conv_base + CONV_FINISH_OFF,
                        x_src,
                        nxt_w,
                        bs.bx,
                        nxt_o,
                        rows,
                    )?;
                } else {
                    let mut a = KernelArgs::new();
                    a.push(bs.ox).push(bs.coefx).push(lay.ffn_conv_base + CONV_FINISH_OFF)
                        .push(bs.bx).push(x_src).push(0u64).push(0u64)
                        .push(DF_CONV_COEF as u32).push(COEF_FINISH_OFF).push(DF_CONV_NG as u32).push(DF_BLOCK as u32)
                        .push(nxt_w).push(nxt_o).push(DF_EPS).push(DF_WADD);
                    launch_kernel(k.conv, [rows as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
                }
                x_src = bs.bx;
            }
        }

        // final norm into each runner's own s.h (rows 1..7 are the
        // selector's sel_h; the gather above reads them per sequence).
        for s in 0..c {
            let r = &runners[s];
            let mut a = KernelArgs::new();
            a.push(x_src + s as u64 * row_bf).push(r.b.norm).push(r.s.h).push(DF_EPS).push(DF_WADD).push(DF_HIDDEN as u32);
            launch_kernel(k.rmsnorm, [DF_BLOCK as u32, 1, 1], [256, 1, 1], 0, stream, &mut a)?;
        }
        Ok(())
    }

    /// The 5 drafter layers + `dflash.norm` over the block; the final normed
    /// hidden states land in `s.h`. `use_conv` selects the Wave 33B conv
    /// path (per-layer `dflash_conv` query pass) or the Wave 28B
    /// greedy path (norm-fused residuals, no convolutions).
    fn run_block(
        &mut self,
        block_emb_dev: u64,
        pos_start: usize,
        use_conv: bool,
    ) -> Result<(), RuntimeError> {
        self.stage_positions(pos_start)?;
        self.stage_meta(self.ctx_len as u32, 0)?;
        self.run_block_launches(block_emb_dev, use_conv)
    }

    /// Wave 42B: the capturable part of the query pass — every launch with
    /// fixed pointers, reading positions/slots/ctx_len from device planes.
    fn run_block_launches(
        &mut self,
        block_emb_dev: u64,
        use_conv: bool,
    ) -> Result<(), RuntimeError> {

        // The conv base tensors are [2, taps, hidden]: one half is
        // taps * hidden * 2 bytes = 8192, so the finish half starts there.
        const CONV_FINISH_OFF: u64 = (DF_CONV_TAPS * DF_HIDDEN * 2) as u64;

        let mut x_src = block_emb_dev;
        for l in 0..DF_LAYERS {
            let lay = &self.b.layers[l];
            // attention half (l > 0 already had attn_norm fused into prior ffn conv_finish)
            if use_conv {
                // h = attn_norm(x); coef = attn_conv_proj(h); h2 = conv_prepare(h)
                if l == 0 {
                    self.rmsnorm(x_src, lay.attn_norm, self.s.h, DF_BLOCK)?;
                }
                self.conv_prep(lay.attn_conv_proj, lay.attn_conv_base)?;
            } else {
                self.normquant(x_src, lay.attn_norm, self.s.qi8, self.s.qs, DF_BLOCK)?;
            }

            let dk = DF_N_KV * DF_HEAD;
            let use_wmma_q = self.wmma_fn.is_some() && (self.wmma_mask & (1u32 << W45_Q)) != 0;
            let use_wmma_kv = self.wmma_fn.is_some() && (self.wmma_mask & (1u32 << W45_KV)) != 0;
            if !use_wmma_q && !use_wmma_kv {
                // Wave 70C: single-launch packed Q+K+V (192 blocks x 2 rows/wave).
                let qkv_desc = self.s.ing_desc + ((DF_LAYERS * 8 + l * 9) * 8) as u64;
                let mut ka = KernelArgs::new();
                ka.push(self.s.qi8)
                    .push(self.s.qs)
                    .push(qkv_desc)
                    .push(0u64)
                    .push(0u64)
                    .push(DF_HIDDEN as u32)
                    .push((DF_N_Q * DF_HEAD + 2 * dk) as u32)
                    .push(DF_BLOCK as u32)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0u64)
                    .push(0xFFFF_FFFEu32)
                    .push(1u32);
                launch_kernel(
                    self.k.affine_gemm_t8,
                    [((DF_N_Q * DF_HEAD + 2 * dk + 15) / 16) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut ka,
                )?;
            } else {
                self.gemm_res(self.s.qi8, self.s.qs, &lay.attn_q, self.s.q, DF_HIDDEN, DF_N_Q * DF_HEAD, 0, 1, W45_Q)?;
                if !self.gemm_wmma(
                    W45_KV,
                    self.s.qi8,
                    self.s.qs,
                    &lay.attn_k,
                    self.s.k,
                    DF_HIDDEN,
                    2 * dk,
                    0,
                    DF_BLOCK,
                    Some((&lay.attn_v, self.s.v, dk)),
                )? {
                    let mut a = KernelArgs::new();
                    a.push(self.s.qi8)
                        .push(self.s.qs)
                        .push(lay.attn_k.codes)
                        .push(lay.attn_k.scales)
                        .push(self.s.k)
                        .push(DF_HIDDEN as u32)
                        .push((2 * dk) as u32)
                        .push(8u32)
                        .push(0u64)
                        .push(lay.attn_v.codes)
                        .push(lay.attn_v.scales)
                        .push(self.s.v)
                        .push(dk as u32)
                        .push(1u32);
                    launch_kernel(
                        self.k.affine_gemm_t8,
                        [((2 * dk + 7) / 8) as u32, 1, 1],
                        [256, 1, 1],
                        8 * DF_HIDDEN,
                        self.stream,
                        &mut a,
                    )?;
                }
            }
            let mut a = KernelArgs::new();
            a.push(self.s.q)
                .push(self.s.k)
                .push(self.s.v)
                .push(lay.attn_q_norm)
                .push(lay.attn_k_norm)
                .push(self.s.cos)
                .push(self.s.sin)
                .push(self.s.pos)
                .push(self.s.slot)
                .push(self.s.q) // q_out in place (each wave reads then writes its own row)
                .push(self.s.win_k[l])
                .push(self.s.win_v[l])
                .push(DF_EPS)
                .push(DF_WADD)
                .push(DF_N_Q as u32)
                .push(DF_N_KV as u32)
                .push((DF_WINDOW + DF_BLOCK) as u32)
                .push(0u32) // Wave 54B: default k/v row strides
                .push(0u32);
            self.launch(
                self.k.qknorm_rope,
                [DF_BLOCK as u32, (DF_N_Q + 2 * DF_N_KV) as u32, 1],
                [32, 1, 1],
                &mut a,
            )?;
            if let Some((f_split, f_comb)) = self.splitkv_kernels() {
                self.launch_attn_splitkv(
                    self.stream,
                    f_split,
                    f_comb,
                    self.s.q,
                    self.s.win_k[l],
                    self.s.win_v[l],
                    self.s.meta,
                    self.s.ai8,
                    self.s.as_,
                    0u64,
                    DF_BLOCK,
                    3,
                )?;
            } else {
                let attn_q_desc = self.s.ing_desc + ((DF_LAYERS * 8 + DF_LAYERS * 9) * 8) as u64;
                let mut a = KernelArgs::new();
                a.push(self.s.q)
                    .push(self.s.win_k[l])
                    .push(self.s.win_v[l])
                    .push(attn_q_desc)
                    .push(DF_ATTN_SCALE)
                    .push(self.s.meta)
                    .push((DF_BLOCK as u32) | 0xC000_0000u32)
                    .push(DF_N_Q as u32)
                    .push(DF_N_KV as u32);
                let (attn_fn, attn_grid, attn_block) = self.attn_launch();
                self.launch(attn_fn, attn_grid, attn_block, &mut a)?;
            }
            if use_conv {
                // h = o_proj(attn); x = conv_finish(h) + x; h_norm = ffn_norm(x)
                self.gemm_res(self.s.ai8, self.s.as_, &lay.attn_output, self.s.o, DF_HIDDEN, DF_HIDDEN, 0, 1, W45_O)?;
                self.conv_finish(self.s.o, lay.attn_conv_base + CONV_FINISH_OFF, self.s.ffn, x_src, lay.ffn_norm, self.s.h)?;
                x_src = self.s.ffn;
            } else {
                self.gemm_res(self.s.ai8, self.s.as_, &lay.attn_output, self.s.x, DF_HIDDEN, DF_HIDDEN, x_src, 1, W45_O)?;
                x_src = self.s.x;
            }

            // feed-forward half
            if use_conv {
                self.conv_prep(lay.ffn_conv_proj, lay.ffn_conv_base)?;
            } else {
                self.normquant(x_src, lay.ffn_norm, self.s.qi8, self.s.qs, DF_BLOCK)?;
            }
            self.gemm_t8(
                self.s.qi8,
                self.s.qs,
                &lay.ffn_gate_up,
                self.s.gu,
                DF_HIDDEN,
                2 * DF_N_FF,
            )?;
            let mut a = KernelArgs::new();
            a.push(self.s.gu).push(self.s.fi8).push(self.s.fs).push(DF_N_FF as u32);
            self.launch(
                self.k.swiglu_quant,
                [DF_BLOCK as u32, (DF_N_FF / 2048) as u32, 1],
                [512, 1, 1],
                &mut a,
            )?;
            if use_conv {
                let nxt_norm = if l + 1 < DF_LAYERS { self.b.layers[l + 1].attn_norm } else { self.b.norm };
                self.gemm_res(self.s.fi8, self.s.fs, &lay.ffn_down, self.s.o, DF_N_FF, DF_HIDDEN, 0, 1, W45_DN)?;
                self.conv_finish(self.s.o, lay.ffn_conv_base + CONV_FINISH_OFF, self.s.x, x_src, nxt_norm, self.s.h)?;
                x_src = self.s.x;
            } else {
                self.gemm_res(self.s.fi8, self.s.fs, &lay.ffn_down, self.s.x, DF_N_FF, DF_HIDDEN, x_src, 1, W45_DN)?;
                x_src = self.s.x;
            }
        }

        // final norm into s.h (rows 1..7 are the selector's sel_h). Fused above when use_conv=true.
        if !use_conv {
            self.rmsnorm(x_src, self.b.norm, self.s.h, DF_BLOCK)?;
        }
        Ok(())
    }

    /// Wave 28B greedy head: batched argmax draft head + GPU fold + host
    /// reduce over the 7 mask rows of `s.h`.
    fn head_greedy(&mut self) -> Result<[u32; 7], RuntimeError> {
        self.greedy_launches()?;
        self.greedy_reduce()
    }

    /// Wave 42B: capturable part of the greedy head (argmax + GPU fold).
    fn greedy_launches(&mut self) -> Result<(), RuntimeError> {
        let mut a = KernelArgs::new();
        a.push(self.s.h + (DF_HIDDEN * 2) as u64)
            .push(self.b.draft_head.codes)
            .push(self.b.draft_head.scales)
            .push(self.b.draft_head.zeros)
            .push(self.s.pmax)
            .push(self.s.pid)
            .push(DF_HIDDEN as u32)
            .push(DF_VOCAB as u32)
            .push((DF_BLOCK - 1) as u32); // t_count = 7 mask rows
        self.launch(
            self.k.draft_head_r4,
            [DF_N_CHUNKS as u32, 1, 1],
            [256, 1, 1],
            &mut a,
        )?;

        // Wave 28B: fold the partials on the GPU (max is order-insensitive;
        // ties keep the lowest chunk id), then read only DF_N_FOLDS values
        // per token instead of DF_N_CHUNKS (4.4 KiB instead of 435 KiB).
        let mut fa = KernelArgs::new();
        fa.push(self.s.pmax)
            .push(self.s.pid)
            .push(self.s.fmax)
            .push(self.s.fid)
            .push(DF_N_CHUNKS as u32)
            .push(DF_FOLD as u32)
            .push((DF_BLOCK - 1) as u32);
        self.launch(
            self.k.partial_fold,
            [DF_N_FOLDS as u32, (DF_BLOCK - 1) as u32, 1],
            [32, 1, 1],
            &mut fa,
        )?;
        Ok(())
    }

    /// Wave 42B: host part of the greedy head — the fold-plane readback and
    /// the per-token max reduce (stays OUTSIDE the hipGraph tape).
    fn greedy_reduce(&self) -> Result<[u32; 7], RuntimeError> {
        // Device layout: [DF_BLOCK rows][DF_N_FOLDS] fmax then the same
        // shape for fid (row 0 is written by nobody: t_count = 7).
        let mut both = [0u32; 2 * DF_BLOCK * DF_N_FOLDS];
        self.d2h(bytes_of_mut(&mut both), self.s.fmax)?;
        self.rt.stream_synchronize(self.stream)?;
        let fmax = core::array::from_fn::<f32, { 7 * DF_N_FOLDS }, _>(|i| {
            f32::from_bits(both[(i / DF_N_FOLDS) * DF_N_FOLDS + i % DF_N_FOLDS])
        });
        let fid = core::array::from_fn::<i32, { 7 * DF_N_FOLDS }, _>(|i| {
            both[DF_BLOCK * DF_N_FOLDS + (i / DF_N_FOLDS) * DF_N_FOLDS + i % DF_N_FOLDS] as i32
        });

        let mut out = [0u32; 7];
        for i in 0..7 {
            let (mut best, mut bid) = (-1e30f32, -1i32);
            for f in 0..DF_N_FOLDS {
                let p = i * DF_N_FOLDS + f;
                // strict > keeps the lowest fold (hence lowest chunk) on ties
                if fmax[p] > best {
                    best = fmax[p];
                    bid = fid[p];
                }
            }
            out[i] = bid.max(0) as u32;
        }
        Ok(out)
    }

    /// Wave 33B / Wave 88 selector head: per-chunk top-16 over the bf16 draft
    /// logits (row_topk's rule), global merge, `hidden_projection` of the mask
    /// rows, greedy `dflash_select` walk from the anchor token, and async
    /// pinned D2H of `sel_out` into `draft_pin + 128`.
    fn head_selected_async(&mut self, anchor_token: u32) -> Result<Instant, RuntimeError> {
        self.stage_meta(self.ctx_len as u32, anchor_token as u32)?;
        let probe = self.probe;
        let mut t = Instant::now();
        self.head_launches(probe, &mut t)?;
        let ptr = self.draft_pin_ptr()?;
        self.d2h(
            unsafe { std::slice::from_raw_parts_mut((ptr as *mut u8).add(128), 7 * 4) },
            self.s.sel_out,
        )?;
        Ok(t)
    }

    /// Wave 42B: the capturable head sequence (head top-k, merge, rerank,
    /// hidden_projection, select). All pointers fixed; the anchor and
    /// ctx_len come from `s.meta` (staged by the caller OUTSIDE the tape).
    /// `probe` keeps the Wave 40B per-stage syncs for the reference path.
    fn head_launches(&mut self, probe: bool, t: &mut Instant) -> Result<(), RuntimeError> {
        let (n_chunks_u32, use_cmax) = if self.use_draft_vocab {
            let n_listed = self
                .draft_vocab
                .as_ref()
                .map_or(28_096, |dv| dv.n_listed()) as u32;
            let n_chunks = n_listed.div_ceil(16);
            let use_cmax = true;
            let n_rows_arg = ((DF_BLOCK - 1) as u32) | 0x8000_0000u32;
            let mut a = KernelArgs::new();
            a.push(self.s.h + (DF_HIDDEN * 2) as u64)
                .push(self.b.draft_head.codes)
                .push(self.b.draft_head.scales)
                .push(self.b.draft_head.zeros)
                .push(self.s.draft_vocab_ids)
                .push(self.s.part_val)
                .push(self.s.part_id)
                .push(DF_HIDDEN as u32)
                .push(n_listed)
                .push(n_rows_arg);
            self.launch(
                self.k.draft_head_topk_listed,
                [n_chunks, 1, 1],
                [256, 1, 1],
                &mut a,
            )?;
            (n_chunks, use_cmax)
        } else {
            let use_cmax = self.head_wmma.is_none();
            let n_rows_arg = if use_cmax { ((DF_BLOCK - 1) as u32) | 0x8000_0000u32 } else { (DF_BLOCK - 1) as u32 };
            let mut a = KernelArgs::new();
            a.push(self.s.h + (DF_HIDDEN * 2) as u64)
                .push(self.b.draft_head.codes)
                .push(self.b.draft_head.scales)
                .push(self.b.draft_head.zeros)
                .push(self.s.part_val)
                .push(self.s.part_id)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(n_rows_arg);
            match self.head_wmma {
                Some(f) => {
                    // Wave 52B: WMMA twin uses the batch ABI (+ n_seqs); the
                    // 7 block rows fit the single 16-row window (grid.y = 1).
                    a.push(1u32);
                    self.launch(
                        f,
                        [DF_N_TOPK_CHUNKS as u32, 1, 1],
                        [256, 1, 1],
                        &mut a,
                    )?;
                }
                None => self.launch(
                    self.k.draft_head_topk,
                    [DF_N_TOPK_CHUNKS as u32, 1, 1],
                    [256, 1, 1],
                    &mut a,
                )?,
            }
            (DF_N_TOPK_CHUNKS as u32, use_cmax)
        };
        if probe {
            self.rt.stream_synchronize(self.stream)?;
            self.stage_ms[1] = t.elapsed().as_secs_f64() * 1e3;
            *t = Instant::now();
        }

        // Wave 70C: fork hp (sel_proj, 16 WGs) onto aux_streams[0] right
        // after draft_head_topk so it overlaps merge_s2 + rerank (7 WGs each)
        // on idle CUs, joining before select.
        let head_fj = !probe
            && self.df_fork_join
            && !self.aux_streams.is_empty()
            && self.aux_events.len() >= 2;
        if head_fj {
            let aux_st = self.aux_streams[0].handle();
            self.aux_events[0].record_raw(self.stream)?;
            self.rt
                .stream_wait_event(aux_st, self.aux_events[0].handle(), 0)?;
            self.bf16_gemm_on(
                aux_st,
                self.s.h + (DF_HIDDEN * 2) as u64,
                self.b.sel_proj,
                self.s.hp,
                DF_HIDDEN,
                DF_SEL_RANK,
                DF_BLOCK - 1,
            )?;
            self.aux_events[1].record_raw(aux_st)?;
        }

        let rerank_on = self.b.lm_head.is_some();
        let out_k: u32 = if rerank_on { DF_RERANK_R as u32 } else { DF_SEL_K as u32 };
        let pw_s1 = if use_cmax {
            (DF_TOPK_PW as u32)
                | 0x8000_0000u32
                | if self.use_draft_vocab { 0x4000_0000u32 } else { 0u32 }
        } else {
            DF_TOPK_PW as u32
        };
        let part_id_s1 = if use_cmax && self.use_draft_vocab {
            self.s.draft_vocab_ids
        } else {
            self.s.part_id
        };
        // Wave 69C: cmax threshold filter + G=8 two-stage merge beats single-stage.
        let ts = std::env::var_os("FERRITE_MERGE_TS")
            .map(|v| v != "0")
            .unwrap_or(use_cmax || self.use_draft_vocab);
        if ts {
            const MERGE_TS_G: u32 = DF_MERGE_TS_G as u32;
            let span = n_chunks_u32.div_ceil(MERGE_TS_G);
            let mut m1 = KernelArgs::new();
            m1.push(self.s.part_val)
                .push(part_id_s1)
                .push(self.s.stage_val)
                .push(self.s.stage_id)
                .push(n_chunks_u32)
                .push(0u32)
                .push(span)
                .push(out_k)
                .push(pw_s1);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, MERGE_TS_G, 1], [256, 1, 1], &mut m1)?;
            let mut m2 = KernelArgs::new();
            m2.push(self.s.stage_val)
                .push(self.s.stage_id)
                .push(self.s.cand_val)
                .push(self.s.cand_id)
                .push(MERGE_TS_G)
                .push(0u32)
                .push(MERGE_TS_G)
                .push(out_k)
                .push(out_k);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, 1, 1], [256, 1, 1], &mut m2)?;
        } else {
        let mut m = KernelArgs::new();
        m.push(self.s.part_val)
            .push(part_id_s1)
            .push(self.s.cand_val)
            .push(self.s.cand_id)
            .push(n_chunks_u32)
            .push(0u32)
            .push(n_chunks_u32)
            .push(out_k)
            .push(pw_s1);
        self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, 1, 1], [256, 1, 1], &mut m)?;
        }
        if probe {
            self.rt.stream_synchronize(self.stream)?;
            self.stage_ms[2] = t.elapsed().as_secs_f64() * 1e3;
            *t = Instant::now();
        }

        // Wave 35B: DraftHeadQ2 op_drerank — rescore the 32 coarse
        // candidates against the target's i8 head, re-sort and keep the
        // exact top-16 in place before dflash_select (issued
        // between row_topk and the selector; the selector reads the first
        // sel_topk columns of the re-sorted row).
        if let Some(lm) = self.b.lm_head {
            let mut rr = KernelArgs::new();
            rr.push(self.s.h + (DF_HIDDEN * 2) as u64)
                .push(lm.codes)
                .push(lm.scales)
                .push(self.s.cand_val)
                .push(self.s.cand_id)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(DF_SEL_K as u32);
            self.launch(self.k.rerank, [(DF_BLOCK - 1) as u32, 1, 1], [1024, 1, 1], &mut rr)?;
        }
        if probe {
            self.rt.stream_synchronize(self.stream)?;
            self.stage_ms[3] = t.elapsed().as_secs_f64() * 1e3;
            *t = Instant::now();
        }

        // hp = sel_proj @ sel_h^T: [7, 2048] x [256, 2048] -> [7, 256] bf16.
        if head_fj {
            self.rt
                .stream_wait_event(self.stream, self.aux_events[1].handle(), 0)?;
        } else {
            self.bf16_gemm(
                self.s.h + (DF_HIDDEN * 2) as u64,
                self.b.sel_proj,
                self.s.hp,
                DF_HIDDEN,
                DF_SEL_RANK,
                DF_BLOCK - 1,
            )?;
        }

        let mut s = KernelArgs::new();
        s.push(self.s.cand_id)
            .push(self.s.cand_val)
            .push(self.s.hp)
            .push(self.s.meta + 4)
            .push(self.b.sel_pred)
            .push(self.b.sel_succ)
            .push(self.s.sel_out)
            .push((DF_BLOCK - 1) as u32)
            .push(DF_SEL_K as u32)
            .push(DF_SEL_RANK as u32)
            .push(DF_VOCAB as u32);
        self.launch(self.k.select, [1, 1, 1], [256, 1, 1], &mut s)?;
        if probe {
            self.rt.stream_synchronize(self.stream)?;
            self.stage_ms[4] = t.elapsed().as_secs_f64() * 1e3;
            *t = Instant::now();
        }
        Ok(())
    }


    /// Trim/set the sliding-window write cursor after acceptance: `new_ctx_len`
    /// context rows are live (committed), everything the query pass appended
    /// beyond them is dropped.
    pub fn rollback_window(&mut self, new_ctx_len: usize) -> Result<(), RuntimeError> {
        if new_ctx_len > self.ctx_len {
            return Err(RuntimeError::Geometry(format!(
                "rollback to {new_ctx_len} beyond live ctx_len {}",
                self.ctx_len
            )));
        }
        let drop = self.ctx_len - new_ctx_len;
        self.ctx_len = new_ctx_len;
        self.kv_cursor = if new_ctx_len == 0 {
            0
        } else {
            (self.kv_cursor + DF_WINDOW - drop) % DF_WINDOW
        };
        Ok(())
    }

    /// Wave 70C: microsecond-level per-kernel profile of C=1 `ingest_tape_c1`
    /// and `draft_tape` (batch-10 back-to-back launches per kernel to amortize
    /// `stream_synchronize` overhead).
    pub fn profile_c1_breakdown(
        &mut self,
        taps_dev: u64,
        n_ctx: usize,
        block_emb_dev: u64,
        pos_start: usize,
        anchor_token: u32,
    ) -> Result<(), RuntimeError> {
        const REPS: usize = 20;
        const BATCH: usize = 10;
        fn bench_us<F: FnMut() -> Result<(), RuntimeError>>(
            rt: &HipRuntime,
            stream: *mut c_void,
            mut f: F,
        ) -> Result<f64, RuntimeError> {
            for _ in 0..5 {
                f()?;
            }
            rt.stream_synchronize(stream)?;
            let mut sum = 0.0f64;
            for _ in 0..REPS {
                let t0 = Instant::now();
                for _ in 0..BATCH {
                    f()?;
                }
                rt.stream_synchronize(stream)?;
                let us = t0.elapsed().as_secs_f64() * 1e6 / BATCH as f64;
                sum += us;
            }
            Ok(sum / REPS as f64)
        }

        let rt = self.rt.clone();
        let stream = self.stream;

        // 1. E2E graphed ingest_context_taps for n_ctx = 1, 2, 4, 5 (preserve state after).
        let saved_ctx = self.ctx_len;
        let saved_cur = self.kv_cursor;
        for &nc in &[1usize, 2, 4, 5] {
            let sp = (pos_start + 1).max(nc);
            self.ctx_len = saved_ctx;
            self.kv_cursor = saved_cur;
            for _ in 0..4 {
                self.ctx_len = saved_ctx;
                self.kv_cursor = saved_cur;
                self.ingest_context_taps(taps_dev, nc, sp)?;
            }
            rt.stream_synchronize(stream)?;
            let mut sum = 0.0f64;
            let mut best = f64::INFINITY;
            for _ in 0..REPS {
                self.ctx_len = saved_ctx;
                self.kv_cursor = saved_cur;
                let t0 = Instant::now();
                self.ingest_context_taps(taps_dev, nc, sp)?;
                rt.stream_synchronize(stream)?;
                let us = t0.elapsed().as_secs_f64() * 1e6;
                sum += us;
                if us < best {
                    best = us;
                }
            }
            println!("  PROF  ingest_context_taps(n_ctx={nc}) graphed: avg {:.1} us (min {:.1} us)", sum / REPS as f64, best);
        }
        self.ctx_len = saved_ctx;
        self.kv_cursor = saved_cur;

        // 2. Per-kernel ingest_tape_c1 (n_ctx).
        let dk = DF_N_KV * DF_HEAD;
        let lay0 = self.b.layers[0];
        let u_iqu = bench_us(&rt, stream, || self.quant(taps_dev, self.s.qi8, self.s.qs, DF_K_FC, n_ctx))?;
        let u_ifc = bench_us(&rt, stream, || self.gemm_rows_t8(self.s.qi8, self.s.qs, &self.b.fc, self.s.c, n_ctx, DF_K_FC, DF_HIDDEN, None))?;
        let u_inq = bench_us(&rt, stream, || self.normquant(self.s.c, self.b.hidden_norm, self.s.qi8, self.s.qs, n_ctx))?;
        let u_ikv = bench_us(&rt, stream, || {
            self.gemm_rows_t8(self.s.qi8, self.s.qs, &lay0.attn_k, self.s.gu, n_ctx, DF_HIDDEN, 2 * dk, Some((&lay0.attn_v, self.s.gu + (DF_BLOCK * dk * 2) as u64, dk)))
        })?;
        let u_iqk = bench_us(&rt, stream, || {
            let mut a = KernelArgs::new();
            a.push(self.s.h).push(self.s.gu).push(self.s.gu + (DF_BLOCK * dk * 2) as u64)
                .push(lay0.attn_k_norm).push(lay0.attn_k_norm)
                .push(self.s.cos).push(self.s.sin).push(self.s.pos).push(self.s.slot)
                .push(self.s.q).push(self.s.win_k[0]).push(self.s.win_v[0])
                .push(DF_EPS).push(DF_WADD).push(0u32).push(DF_N_KV as u32).push(DF_WINDOW as u32)
                .push(0u32).push(0u32);
            self.launch(self.k.qknorm_rope, [n_ctx as u32, (2 * DF_N_KV) as u32, 1], [32, 1, 1], &mut a)
        })?;
        let ing_sum = u_iqu + u_ifc + u_inq + 5.0 * (u_ikv + u_iqk);
        println!(
            "  PROF  ingest_tape_c1(n_ctx={n_ctx}) kernels: quant {u_iqu:.1} + fc {u_ifc:.1} + normquant {u_inq:.1} + 5x(kv {u_ikv:.1} + qk {u_iqk:.1}) = {ing_sum:.1} us"
        );

        // 3. Per-kernel draft_tape (1 layer x 5 + L0 + head).
        self.stage_block_emb(block_emb_dev)?;
        self.stage_positions(pos_start)?;
        self.stage_meta(self.ctx_len as u32, anchor_token)?;
        rt.stream_synchronize(stream)?;

        const CONV_FINISH_OFF: u64 = (DF_CONV_TAPS * DF_HIDDEN * 2) as u64;
        let u_rmsnorm = bench_us(&rt, stream, || self.rmsnorm(self.s.blk, lay0.attn_norm, self.s.h, DF_BLOCK))?;
        let (u_aconv_p, u_aconv_q) = if let Some(f) = self.w90_conv_kernel("ferrite_w90_dflash_conv_proj_prep_quant_i8") {
            let p = bench_us(&rt, stream, || {
                self.launch_w90_conv_proj_prep(
                    f,
                    self.s.h,
                    lay0.attn_conv_proj,
                    lay0.attn_conv_base,
                    self.s.coef,
                    self.s.qi8,
                    self.s.qs,
                )
            })?;
            (p, 0.0f64)
        } else {
            let p = bench_us(&rt, stream, || self.bf16_gemm(self.s.h, lay0.attn_conv_proj, self.s.coef, DF_HIDDEN, DF_CONV_COEF, DF_BLOCK))?;
            let q = bench_us(&rt, stream, || self.conv(self.s.h, self.s.coef, lay0.attn_conv_base, 0, 0, self.s.qi8, self.s.qs, 0, 0, 0))?;
            (p, q)
        };
        let u_aqkv = bench_us(&rt, stream, || {
            let qkv_desc = self.s.ing_desc + ((DF_LAYERS * 8) * 8) as u64;
            let mut ka = KernelArgs::new();
            ka.push(self.s.qi8).push(self.s.qs).push(qkv_desc).push(0u64).push(0u64)
                .push(DF_HIDDEN as u32).push((DF_N_Q * DF_HEAD + 2 * dk) as u32)
                .push(DF_BLOCK as u32).push(0u64).push(0u64).push(0u64).push(0u64)
                .push(0xFFFF_FFFEu32).push(1u32);
            launch_kernel(self.k.affine_gemm_t8, [((DF_N_Q * DF_HEAD + 2 * dk + 15) / 16) as u32, 1, 1], [256, 1, 1], 0, stream, &mut ka)?;
            Ok(())
        })?;
        let u_qkr = bench_us(&rt, stream, || {
            let mut a = KernelArgs::new();
            a.push(self.s.q).push(self.s.k).push(self.s.v).push(lay0.attn_q_norm).push(lay0.attn_k_norm)
                .push(self.s.cos).push(self.s.sin).push(self.s.pos).push(self.s.slot).push(self.s.q)
                .push(self.s.win_k[0]).push(self.s.win_v[0]).push(DF_EPS).push(DF_WADD)
                .push(DF_N_Q as u32).push(DF_N_KV as u32).push((DF_WINDOW + DF_BLOCK) as u32).push(0u32).push(0u32);
            self.launch(self.k.qknorm_rope, [DF_BLOCK as u32, (DF_N_Q + 2 * DF_N_KV) as u32, 1], [32, 1, 1], &mut a)
        })?;
        let u_attn = bench_us(&rt, stream, || {
            if let Some((f_split, f_comb)) = self.splitkv_kernels() {
                self.launch_attn_splitkv(
                    self.stream,
                    f_split,
                    f_comb,
                    self.s.q,
                    self.s.win_k[0],
                    self.s.win_v[0],
                    self.s.meta,
                    self.s.ai8,
                    self.s.as_,
                    0u64,
                    DF_BLOCK,
                    3,
                )
            } else {
                let attn_q_desc = self.s.ing_desc + ((DF_LAYERS * 8 + DF_LAYERS * 9) * 8) as u64;
                let mut a = KernelArgs::new();
                a.push(self.s.q).push(self.s.win_k[0]).push(self.s.win_v[0]).push(attn_q_desc)
                    .push(DF_ATTN_SCALE).push(self.s.meta).push((DF_BLOCK as u32) | 0xC000_0000u32)
                    .push(DF_N_Q as u32).push(DF_N_KV as u32);
                let (attn_fn, attn_grid, attn_block) = self.attn_launch();
                self.launch(attn_fn, attn_grid, attn_block, &mut a)
            }
        })?;
        let u_aquant = 0.0f64;
        let u_ao = bench_us(&rt, stream, || self.gemm_res(self.s.ai8, self.s.as_, &lay0.attn_output, self.s.o, DF_HIDDEN, DF_HIDDEN, 0, 1, W45_O))?;
        let u_aconv_f = bench_us(&rt, stream, || self.conv_finish(self.s.o, lay0.attn_conv_base + CONV_FINISH_OFF, self.s.ffn, self.s.blk, lay0.ffn_norm, self.s.h))?;
        let (u_fconv_p, u_fconv_q) = if let Some(f) = self.w90_conv_kernel("ferrite_w90_dflash_conv_proj_prep_quant_i8") {
            let p = bench_us(&rt, stream, || {
                self.launch_w90_conv_proj_prep(
                    f,
                    self.s.h,
                    lay0.ffn_conv_proj,
                    lay0.ffn_conv_base,
                    self.s.coef,
                    self.s.qi8,
                    self.s.qs,
                )
            })?;
            (p, 0.0f64)
        } else {
            let p = bench_us(&rt, stream, || self.bf16_gemm(self.s.h, lay0.ffn_conv_proj, self.s.coef, DF_HIDDEN, DF_CONV_COEF, DF_BLOCK))?;
            let q = bench_us(&rt, stream, || self.conv(self.s.h, self.s.coef, lay0.ffn_conv_base, 0, 0, self.s.qi8, self.s.qs, 0, 0, 0))?;
            (p, q)
        };
        let u_fgu = bench_us(&rt, stream, || self.gemm_t8(self.s.qi8, self.s.qs, &lay0.ffn_gate_up, self.s.gu, DF_HIDDEN, 2 * DF_N_FF))?;
        let u_swiglu = bench_us(&rt, stream, || {
            let mut a = KernelArgs::new();
            a.push(self.s.gu).push(self.s.fi8).push(self.s.fs).push(DF_N_FF as u32);
            self.launch(self.k.swiglu_quant, [DF_BLOCK as u32, (DF_N_FF / 2048) as u32, 1], [512, 1, 1], &mut a)
        })?;
        let u_fdn = bench_us(&rt, stream, || self.gemm_res(self.s.fi8, self.s.fs, &lay0.ffn_down, self.s.o, DF_N_FF, DF_HIDDEN, 0, 1, W45_DN))?;
        let u_fconv_f = bench_us(&rt, stream, || self.conv_finish(self.s.o, lay0.ffn_conv_base + CONV_FINISH_OFF, self.s.x, self.s.ffn, self.b.norm, self.s.h))?;

        // Run a real block pass so head/merge/rerank have valid inputs.
        self.run_block_launches(self.s.blk, true)?;
        rt.stream_synchronize(stream)?;

        let n_rows_arg = ((DF_BLOCK - 1) as u32) | 0x8000_0000u32;
        let u_head = bench_us(&rt, stream, || {
            let mut a = KernelArgs::new();
            a.push(self.s.h + (DF_HIDDEN * 2) as u64).push(self.b.draft_head.codes).push(self.b.draft_head.scales).push(self.b.draft_head.zeros)
                .push(self.s.part_val).push(self.s.part_id).push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(n_rows_arg);
            self.launch(self.k.draft_head_topk, [DF_N_TOPK_CHUNKS as u32, 1, 1], [256, 1, 1], &mut a)
        })?;
        let out_k = if self.b.lm_head.is_some() { DF_RERANK_R as u32 } else { DF_SEL_K as u32 };
        let pw_s1 = (DF_TOPK_PW as u32) | 0x8000_0000u32;
        let merge_g = DF_MERGE_TS_G as u32;
        let span = (DF_N_TOPK_CHUNKS as u32).div_ceil(merge_g);
        let u_ms1 = bench_us(&rt, stream, || {
            let mut m1 = KernelArgs::new();
            m1.push(self.s.part_val).push(self.s.part_id).push(self.s.stage_val).push(self.s.stage_id)
                .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(span).push(out_k).push(pw_s1);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, merge_g, 1], [256, 1, 1], &mut m1)
        })?;
        let u_ms2 = bench_us(&rt, stream, || {
            let mut m2 = KernelArgs::new();
            m2.push(self.s.stage_val).push(self.s.stage_id).push(self.s.cand_val).push(self.s.cand_id)
                .push(merge_g).push(0u32).push(merge_g).push(out_k).push(out_k);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, 1, 1], [256, 1, 1], &mut m2)
        })?;
        // Ensure valid cand_id before rerank/select.
        {
            let mut m1 = KernelArgs::new();
            m1.push(self.s.part_val).push(self.s.part_id).push(self.s.stage_val).push(self.s.stage_id)
                .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(span).push(out_k).push(pw_s1);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, merge_g, 1], [256, 1, 1], &mut m1)?;
            let mut m2 = KernelArgs::new();
            m2.push(self.s.stage_val).push(self.s.stage_id).push(self.s.cand_val).push(self.s.cand_id)
                .push(merge_g).push(0u32).push(merge_g).push(out_k).push(out_k);
            self.launch(self.k.topk_merge, [(DF_BLOCK - 1) as u32, 1, 1], [256, 1, 1], &mut m2)?;
            rt.stream_synchronize(stream)?;
        }
        let u_rerank = if let Some(lm) = self.b.lm_head {
            bench_us(&rt, stream, || {
                let mut rr = KernelArgs::new();
                rr.push(self.s.h + (DF_HIDDEN * 2) as u64).push(lm.codes).push(lm.scales)
                    .push(self.s.cand_val).push(self.s.cand_id).push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(DF_SEL_K as u32);
                self.launch(self.k.rerank, [(DF_BLOCK - 1) as u32, 1, 1], [1024, 1, 1], &mut rr)
            })?
        } else {
            0.0
        };
        let u_hp = bench_us(&rt, stream, || {
            self.bf16_gemm(self.s.h + (DF_HIDDEN * 2) as u64, self.b.sel_proj, self.s.hp, DF_HIDDEN, DF_SEL_RANK, DF_BLOCK - 1)
        })?;
        let u_sel = bench_us(&rt, stream, || {
            let mut s = KernelArgs::new();
            s.push(self.s.cand_id).push(self.s.cand_val).push(self.s.hp).push(self.s.meta + 4)
                .push(self.b.sel_pred).push(self.b.sel_succ).push(self.s.sel_out)
                .push((DF_BLOCK - 1) as u32).push(DF_SEL_K as u32).push(DF_SEL_RANK as u32).push(DF_VOCAB as u32);
            self.launch(self.k.select, [1, 1, 1], [256, 1, 1], &mut s)
        })?;

        let layer_us = u_aconv_p + u_aconv_q + u_aqkv + u_qkr + u_attn + u_aquant + u_ao + u_aconv_f
            + u_fconv_p + u_fconv_q + u_fgu + u_swiglu + u_fdn + u_fconv_f;
        let trunk_sum = u_rmsnorm + 5.0 * layer_us;
        let head_sum = u_head + u_ms1 + u_ms2 + u_rerank + u_hp + u_sel;
        println!("  PROF  C=1 layer ({layer_us:.1} us x 5 + rms {u_rmsnorm:.1} = {trunk_sum:.1} us):");
        println!("        attn_conv_proj {u_aconv_p:.1} | attn_conv_prep {u_aconv_q:.1} | attn_qkv {u_aqkv:.1}");
        println!("        qknorm_rope {u_qkr:.1} | cross_self_attn_q {u_attn:.1} | attn_o {u_ao:.1} | attn_conv_fin {u_aconv_f:.1}");
        println!("        ffn_conv_proj {u_fconv_p:.1} | ffn_conv_prep {u_fconv_q:.1} | gate_up {u_fgu:.1} | swiglu {u_swiglu:.1} | down {u_fdn:.1} | ffn_conv_fin {u_fconv_f:.1}");
        println!("  PROF  C=1 head+select ({head_sum:.1} us): head {u_head:.1} | merge_s1 {u_ms1:.1} | merge_s2 {u_ms2:.1} | rerank {u_rerank:.1} | hp {u_hp:.1} | select {u_sel:.1}");
        println!("  PROF  C=1 total kernel sum = {:.1} us (trunk {trunk_sum:.1} + head {head_sum:.1})", trunk_sum + head_sum);
        Ok(())
    }
}

// Safety: f32/u32/i32 are 4-byte POD types with no padding; every caller
// passes slices of exactly those kinds (kernel argument / plane staging).
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn bytes_of_mut<T: Copy>(v: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_carve_fits_caps_with_draft_vocab_ids() {
        let mut p = VramArenaPlanner::new(DF_SCRATCH_CAP);
        let sc = Dflash2Scratch::carve(0x1000_0000, &mut p).expect("Dflash2Scratch::carve");
        assert!(sc.draft_vocab_ids >= 0x1000_0000);
        assert_eq!(sc.draft_vocab_ids % 256, 0);
        assert_eq!(sc.ing_pos % 256, 0);
        assert_eq!(sc.ing_slot, sc.ing_pos + (INGEST_PREFILL_MAX_T * 4) as u64);
        assert_eq!(sc.attn_part_o % 256, 0);
        assert_eq!(sc.attn_part_ml % 256, 0);
        assert_eq!(INGEST_PREFILL_MAX_T, 2048);
        assert_eq!(p.used_bytes(), 75_154_688);
        assert!(p.used_bytes() <= DF_SCRATCH_CAP);

        let mut bp = VramArenaPlanner::new(DF_BATCH_SCRATCH_CAP);
        let _bs = Dflash2BatchScratch::carve(0x2000_0000, &mut bp).expect("Dflash2BatchScratch::carve");
        assert!(bp.used_bytes() <= DF_BATCH_SCRATCH_CAP);
    }
}
