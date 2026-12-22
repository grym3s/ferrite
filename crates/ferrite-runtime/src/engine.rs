//! `FerriteEngine` — the Wave 3 Slice A engine runner: ties `Qwen4ModelConfig`,
//! `PagedKvPool`, `HybridPrefixCache`, `ContinuousBatchScheduler`,
//! `DecodeGraphPlan`, `DFlash2AdaptiveWindow`, `PlePrefetchQueue` and
//! `GrammarMask` together behind the [`ExecutionBackend`] trait.
//!
//! Two backends ship with the slice:
//! - [`DryRunBackend`] — deterministic CPU reference (`cpu_ref_layer_step`
//!   per step) that emits deterministic target tokens without touching the
//!   live GPUs; the end-to-end test driver.
//! - [`Gfx1201AqlBackend`] — descriptor holding `AqlTape` + `StepControlSlot`
//!   + `VramBudgetPlan`, ready for live `gfx1201` AQL execution (the tape
//!   consumer is the ghost consumer of the root `CONTEXT.md`; this slice
//!   wires the descriptor, not the submitter).
//!
//! No HTTP/JSON server deps (ADR 0001). No GPU touched by the tests.

use ferrite_hal::aql::AqlTape;
use ferrite_hal::arena::StepControlSlot;
use ferrite_hal::HalError;
use ferrite_kv::{HybridPrefixCache, PagedKvPool, PoolError, SeqId};
use ferrite_weights::{PlePrefetchQueue, RadError};
use serde::Serialize;
use thiserror::Error;

use crate::dflash2_tree::{DFlash2Tree, TreeVerifyOutcome, MAX_TREE_NODES};
use crate::forward_plan::DecodeGraphPlan;
use crate::grammar::GrammarMask;
use crate::model::{Qwen4ModelConfig, cpu_ref_layer_step};
use crate::scheduler::{
    ContinuousBatchScheduler, DecodeRow, PrefillRow, PriorityBand, RequestId, SchedulerConfig, StepBatch,
};
use crate::{DFlash2AdaptiveWindow, VramBudgetPlan};

/// Engine-level error surface.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("kv pool: {0}")]
    Pool(#[from] PoolError),
    #[error("hal: {0}")]
    Hal(#[from] HalError),
    #[error("rad container: {0}")]
    Rad(#[from] RadError),
    #[error("backend failed: {0}")]
    Backend(String),
    #[error("unknown request {0:?}")]
    UnknownRequest(RequestId),
    #[error("step produced no rows (nothing to execute)")]
    EmptyBatch,
    #[error("batch row count {got} does not match {expected} scheduled rows")]
    RowCountMismatch { got: usize, expected: usize },
}

/// One execution step: abstracts the device (or CPU reference) execution of
/// a [`StepBatch`] against the compiled [`DecodeGraphPlan`].
///
/// Contract: `execute_step` returns exactly one sampled token per scheduled
/// row, in batch order — decode rows first (in `batch.decode` order), then
/// prefill rows (in `batch.prefill` order). Prefill rows emit their first
/// generated token (the token after the prompt chunk); decode rows emit the
/// next target token. `ple_vec` is the Layer-2 PLE injection vector (<= 320
/// words, overlapped behind Layer 0 per ADR 0002).
pub trait ExecutionBackend {
    fn execute_step(
        &mut self,
        batch: &StepBatch,
        plan: &DecodeGraphPlan,
        ple_vec: &[f32],
    ) -> Result<Vec<u32>, EngineError>;

    /// Wave 8 Slice C: deterministic branching-tree drafts for
    /// [`SpeculativeMode::BranchingTree16`]. `top2_candidates[d]` is the
    /// drafter's top-2 at draft position `d + 1` as
    /// `(token_id, draft_prob, alt_token_id, alt_prob)`, fed straight into
    /// [`DFlash2Tree::build_branching`]. The default returns `None` (no
    /// tree drafter), so every existing backend keeps the flat-chain path
    /// unchanged.
    fn propose_tree_candidates(
        &mut self,
        _anchor: u32,
        _max_nodes: usize,
    ) -> Option<[(u32, f32, u32, f32); 3]> {
        None
    }

    /// Wave 8 Slice C: the target's argmax per tree slot (one entry per
    /// tree node, in node order) for greedy tree verification. The default
    /// is a deterministic fallback from the step's sampled target tokens:
    /// every slot repeats the row's sampled token, so the rank-1 draft line
    /// keeps matching and the tree path degenerates to flat-chain
    /// behaviour.
    fn verify_tree_argmax(
        &mut self,
        _tree: &DFlash2Tree,
        step_tokens: &[u32],
    ) -> [u32; MAX_TREE_NODES] {
        let base = step_tokens.first().copied().unwrap_or(0);
        [base; MAX_TREE_NODES]
    }
}

// ---------------------------------------------------------------------------
// DryRunBackend
// ---------------------------------------------------------------------------

/// Deterministic CPU reference backend: runs `cpu_ref_layer_step` once per
/// step over a synthetic residual stream and emits deterministic target
/// tokens derived from the batch. Never touches the live GPUs.
///
/// Token math (deterministic, no RNG):
/// - prefill row -> `(sum of the chunk tokens) % vocab_size`
/// - decode row  -> `(step_index * 31 + seq * 7 + 1) % vocab_size`
pub struct DryRunBackend {
    cfg: Qwen4ModelConfig,
    /// Synthetic residual stream `[hc_count * hidden_size]`, shared across
    /// steps (the recurrent state moves it every step — the step is not a
    /// no-op oracle).
    res: Vec<f32>,
    /// Live GDN state plane `[n_v_heads * 128 * 128]`.
    state: Vec<f32>,
    steps: u64,
    /// Wave 8 Slice C test hook: fixed branching-tree drafts for
    /// [`SpeculativeMode::BranchingTree16`] (`None` = no tree drafter).
    tree_candidates: Option<[(u32, f32, u32, f32); 3]>,
    /// Wave 8 Slice C test hook: fixed per-slot target argmax for tree
    /// verification (`None` = trait default).
    tree_argmax: Option<[u32; MAX_TREE_NODES]>,
}

impl DryRunBackend {
    /// Dry-run backend for `cfg`: allocates the synthetic residual stream and
    /// the GDN state plane once (startup, never in the step path).
    pub fn new(cfg: &Qwen4ModelConfig) -> Self {
        let hidden = cfg.hidden_size;
        Self {
            res: vec![0.01f32; cfg.hc_count * hidden],
            state: vec![0.05f32; cfg.n_v_heads * 128 * 128],
            steps: 0,
            cfg: cfg.clone(),
            tree_candidates: None,
            tree_argmax: None,
        }
    }

    /// Dry-run backend with deterministic branching-tree drafts:
    /// `propose_tree_candidates` always returns `candidates` and
    /// `verify_tree_argmax` always returns `argmax` (the reusable
    /// `DryRunTreeBackend` for `SpeculativeMode::BranchingTree16` tests).
    pub fn with_tree_drafting(
        self,
        candidates: [(u32, f32, u32, f32); 3],
        argmax: [u32; MAX_TREE_NODES],
    ) -> Self {
        Self {
            tree_candidates: Some(candidates),
            tree_argmax: Some(argmax),
            ..self
        }
    }

    /// Steps executed so far (test observability).
    pub const fn steps(&self) -> u64 {
        self.steps
    }
}

impl ExecutionBackend for DryRunBackend {
    fn execute_step(
        &mut self,
        batch: &StepBatch,
        _plan: &DecodeGraphPlan,
        _ple_vec: &[f32],
    ) -> Result<Vec<u32>, EngineError> {
        let cfg = &self.cfg;
        let vocab = cfg.vocab_size as u32;
        // One synthetic HC/norm/FWHT/GDN reference step per engine step:
        // the oracle proves the state plane advances and stays finite.
        // Input vectors are sized from the config (tiny-CI configs differ
        // from the pinned Qwen4 geometry).
        let hc_alpha = vec![0.25f32; cfg.hc_count];
        let hc_beta = vec![0.5f32; cfg.hc_count];
        let q: Vec<f32> = (0..cfg.n_k_heads * 128).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let k: Vec<f32> = (0..cfg.n_k_heads * 128).map(|i| (i as f32) * 0.02 - 0.3).collect();
        let v: Vec<f32> = (0..cfg.n_v_heads * 128).map(|i| (i as f32) * 0.015 + 0.1).collect();
        let alpha_raw = vec![-1.0f32; cfg.n_v_heads];
        let beta_raw = vec![0.0f32; cfg.n_v_heads];
        let ssm_a = vec![-0.1f32; cfg.n_v_heads];
        cpu_ref_layer_step(
            cfg,
            &mut self.res,
            &hc_alpha,
            &hc_beta,
            1e-5,
            &q,
            &k,
            &v,
            &alpha_raw,
            &beta_raw,
            &ssm_a,
            &mut self.state,
        );
        self.steps += 1;

        let mut tokens = Vec::with_capacity(batch.n_seqs());
        for row in &batch.decode {
            let tok = (self.steps * 31 + u64::from(row.seq) * 7 + 1) % u64::from(vocab);
            tokens.push(tok as u32);
        }
        for row in &batch.prefill {
            let sum: u64 = row.tokens.iter().map(|&t| u64::from(t)).sum();
            tokens.push((sum % u64::from(vocab)) as u32);
        }
        Ok(tokens)
    }

    fn propose_tree_candidates(
        &mut self,
        _anchor: u32,
        _max_nodes: usize,
    ) -> Option<[(u32, f32, u32, f32); 3]> {
        self.tree_candidates
    }

    fn verify_tree_argmax(
        &mut self,
        _tree: &DFlash2Tree,
        step_tokens: &[u32],
    ) -> [u32; MAX_TREE_NODES] {
        // Same deterministic fallback as the trait default (every slot
        // repeats the row's sampled token) when no fixed argmax was set.
        self.tree_argmax.unwrap_or({
            let base = step_tokens.first().copied().unwrap_or(0);
            [base; MAX_TREE_NODES]
        })
    }
}

// ---------------------------------------------------------------------------
// Gfx1201AqlBackend
// ---------------------------------------------------------------------------

/// Live `gfx1201` AQL backend descriptor: the recorded [`AqlTape`], the 64 B
/// [`StepControlSlot`] H2D staging block and the solved [`VramBudgetPlan`].
///
/// This slice ships the descriptor ready for live execution; the tape
/// submitter (AQL ring writer + doorbell) is the ghost consumer of the root
/// `CONTEXT.md` and lands with the live loop.
#[derive(Clone, Debug)]
pub struct Gfx1201AqlBackend {
    /// Recorded one-step AQL dispatch tape (zero-branch, zero-alloc replay).
    pub tape: AqlTape,
    /// Per-step 64 B control block copied H2D once per step (ADR 0002).
    pub control: StepControlSlot,
    /// Solved R9700 VRAM budget (resident weights + elastic KV).
    pub budget: VramBudgetPlan,
}

impl Gfx1201AqlBackend {
    /// Descriptor with an empty tape, zeroed control slot and the given
    /// budget. `steps_per_tape` presets the tape capacity.
    pub fn new(budget: VramBudgetPlan, steps_per_tape: usize) -> Self {
        Self {
            tape: AqlTape::with_capacity(steps_per_tape),
            control: StepControlSlot::default(),
            budget,
        }
    }

    /// Fill the control slot from a step batch + window (the per-step H2D
    /// payload). `seq_pos` carries up to 4 sequence positions; longer
    /// batches clamp (the slot is 64 B by contract).
    pub fn prepare_control(&mut self, batch: &StepBatch, step_index: u32, draft_window: u32) {
        self.control.step_index = step_index;
        self.control.batch_tokens = batch.t_tokens as u32;
        self.control.num_seqs_decode = batch.decode.len() as u32;
        self.control.draft_window = draft_window;
        let mut positions = [0u32; 4];
        for (i, row) in batch.decode.iter().enumerate().take(4) {
            positions[i] = row.seq;
        }
        self.control.seq_pos = positions;
    }
}

// ---------------------------------------------------------------------------
// FerriteEngine
// ---------------------------------------------------------------------------

/// Request bookkeeping owned by the engine (the scheduler owns the queue).
#[derive(Clone, Debug)]
struct EngineRequest {
    req: RequestId,
    seq: SeqId,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    max_new: usize,
    finished: bool,
}

/// Engine knobs beyond the scheduler config.
#[derive(Clone, Copy, Debug)]
pub struct EngineConfig {
    /// KV pool pages (`n_pages * block_size` tokens of capacity).
    pub kv_pages: usize,
    /// Conv/QSA-tail ring capacity in tokens (multiple of block_size).
    pub ring_capacity: usize,
    /// Prefix-cache node budget (4-token chunks).
    pub prefix_cache_nodes: usize,
    /// Deterministic draft-acceptance divisor for the DryRun path: a draft
    /// of `W` tokens accepts `step_index % divisor` of them. `divisor = 0`
    /// accepts nothing (pure target-token stepping).
    pub draft_accept_divisor: usize,
    /// Wave 8 Slice C: DFlash2 speculative verification shape. Defaults to
    /// [`SpeculativeMode::FlatChain`] so every existing engine test keeps
    /// its exact behaviour.
    pub speculative_mode: SpeculativeMode,
}

/// Wave 8 Slice C: which DFlash2 speculative verification shape the engine
/// runs per decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeMode {
    /// No drafts: every decode step commits exactly one target token.
    Off,
    /// Wave 3 flat chain: the adaptive window drafts one line per step and
    /// the first rejecting draft truncates the chain
    /// (`ferrite_dflash2_couple_verify` semantics).
    FlatChain,
    /// Wave 6 zero-alloc 16-node branching tree: rank-2 branch hits recover
    /// their subtree past the flat chain's first-miss truncation.
    BranchingTree16,
}

impl Default for SpeculativeMode {
    /// `FlatChain` is the default whenever `dflash2` is enabled: it keeps
    /// every existing engine test 100% backwards-compatible.
    fn default() -> Self {
        Self::FlatChain
    }
}

/// Engine-level counters. Wave 8 Slice C adds the branching-tree counters;
/// all default to 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EngineStats {
    /// Tree verification rounds run in [`SpeculativeMode::BranchingTree16`]
    /// (rounds where the backend actually proposed tree drafts).
    pub tree_rounds: u64,
    /// Rounds whose winning accepted path contains a node that is NOT on
    /// the pure rank-1 left spine — a rank-2 branch recovery the flat
    /// chain could never make.
    pub tree_branch_recoveries: u64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            kv_pages: 64,
            ring_capacity: 64,
            prefix_cache_nodes: 1024,
            draft_accept_divisor: 3,
            speculative_mode: SpeculativeMode::default(),
        }
    }
}

impl EngineConfig {
    /// Tiny CPU-test config: small pool, no draft acceptance beyond the
    /// target token (divisor 0 exercises the pure rollback-to-zero path).
    pub fn tiny() -> Self {
        Self {
            kv_pages: 16,
            ring_capacity: 64,
            prefix_cache_nodes: 256,
            draft_accept_divisor: 0,
            speculative_mode: SpeculativeMode::default(),
        }
    }

    /// Config with the speculative verification mode overridden.
    pub fn with_speculative_mode(mut self, mode: SpeculativeMode) -> Self {
        self.speculative_mode = mode;
        self
    }
}

/// The end-to-end engine runner.
///
/// `step_once` runs one full step: prefix-cache lookup and admission,
/// scheduler batch build (decode-first), PLE prefetch hint, backend execute,
/// DFlash2 verify/rollback + KV commit/trim, adaptive window update, prefix
/// cache insert and finished-seq detection.
pub struct FerriteEngine<B: ExecutionBackend> {
    pub cfg: Qwen4ModelConfig,
    pub config: EngineConfig,
    pub scheduler: ContinuousBatchScheduler,
    pub pool: PagedKvPool,
    pub prefix_cache: HybridPrefixCache,
    pub window: DFlash2AdaptiveWindow,
    pub ple_queue: PlePrefetchQueue,
    pub mask: GrammarMask,
    pub plan: DecodeGraphPlan,
    pub backend: B,
    /// Wave 8 Slice C: branching-tree verification counters.
    pub stats: EngineStats,
    requests: Vec<EngineRequest>,
    step_index: u64,
    /// Synthetic PLE injection vector (stand-in for the Layer-2 gather).
    ple_vec: Vec<f32>,
    last_batch: Option<StepBatch>,
    last_preempted: Vec<RequestId>,
}

impl<B: ExecutionBackend> FerriteEngine<B> {
    /// Build an engine: pool of `config.kv_pages` pages, prefix cache,
    /// scheduler, compiled decode plan and the DFlash2 window.
    pub fn new(
        cfg: Qwen4ModelConfig,
        config: EngineConfig,
        scheduler_config: SchedulerConfig,
        backend: B,
    ) -> Self {
        let scheduler = ContinuousBatchScheduler::new(scheduler_config);
        // Tier 3A completion: `FERRITE_QSA_KV_DTYPE=i4r` selects the rotated
        // 4-bit page layout end to end (pool geometry + exact store/attn
        // kernels); the default stays `i8`, bit-identical to before.
        let kv_dtype = ferrite_kv::KvDtype::from_env();
        let pool = PagedKvPool::new(
            ferrite_kv::QsaKvGeometry::qwen4_35b_a3b(kv_dtype),
            kv_dtype,
            config.kv_pages,
            config.ring_capacity,
        );
        let prefix_cache = HybridPrefixCache::new(config.prefix_cache_nodes);
        let max_draft = cfg.dflash2_layers.max(1);
        let window = DFlash2AdaptiveWindow::new(max_draft);
        let mut plan = DecodeGraphPlan::compile(&cfg, 1, false);
        plan.apply_kv_dtype(kv_dtype);
        let mask = GrammarMask::new(cfg.vocab_size);
        let ple_vec = vec![0.0f32; 320];
        Self {
            cfg,
            config,
            scheduler,
            pool,
            prefix_cache,
            window,
            ple_queue: PlePrefetchQueue::new(),
            mask,
            plan,
            backend,
            stats: EngineStats::default(),
            requests: Vec::new(),
            step_index: 0,
            ple_vec,
            last_batch: None,
            last_preempted: Vec::new(),
        }
    }

    /// Register a request; returns its [`RequestId`].
    pub fn submit_request(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        priority: PriorityBand,
    ) -> RequestId {
        let req = self.scheduler.submit(prompt_tokens.clone(), max_new_tokens, priority);
        self.requests.push(EngineRequest {
            req,
            seq: NO_SEQ, // assigned at admission (step_once)
            prompt: prompt_tokens,
            generated: Vec::new(),
            max_new: max_new_tokens,
            finished: false,
        });
        req
    }

    /// The batch built by the most recent `step_once` (observability).
    pub fn last_batch(&self) -> Option<&StepBatch> {
        self.last_batch.as_ref()
    }

    /// Requests preempted by the most recent `step_once` (observability).
    pub fn last_preempted(&self) -> &[RequestId] {
        &self.last_preempted
    }

    /// Steps executed so far.
    pub const fn step_count(&self) -> u64 {
        self.step_index
    }

    /// The compiled decode plan (observability / tape builder input).
    pub fn plan(&self) -> &DecodeGraphPlan {
        &self.plan
    }

    /// Free KV token capacity of the pool.
    pub fn free_kv_tokens(&self) -> usize {
        (self.pool.n_pages() - self.pool.n_pages_in_use()) * self.pool.block_size()
    }

    fn engine_request(&self, req: RequestId) -> Result<&EngineRequest, EngineError> {
        self.requests.iter().find(|r| r.req == req).ok_or(EngineError::UnknownRequest(req))
    }

    fn engine_request_mut(&mut self, req: RequestId) -> Result<&mut EngineRequest, EngineError> {
        self.requests
            .iter_mut()
            .find(|r| r.req == req)
            .ok_or(EngineError::UnknownRequest(req))
    }

    /// Run one engine step. Returns `None` when no request is schedulable
    /// (nothing to do); otherwise the batch that ran and the tokens produced.
    pub fn step_once(&mut self) -> Result<Option<StepOutcome>, EngineError> {
        // --- 1. Seq assignment + prefix-cache lookup for waiting requests.
        // Every waiting request gets its KV seq now (the batch build needs
        // it), then a cached prefix forks the checkpoint owner and advances
        // the cursor so the batch's prefill chunks start after the matched
        // prefix.
        let waiting: Vec<RequestId> = self
            .scheduler
            .phase_of_all()
            .into_iter()
            .filter(|(_, phase)| *phase == crate::scheduler::RequestPhase::Waiting)
            .map(|(req, _)| req)
            .collect();
        for &req in &waiting {
            let needs_seq = self.engine_request(req)?.seq == NO_SEQ;
            if needs_seq {
                let seq = self.pool.new_seq();
                self.engine_request_mut(req)?.seq = seq;
                self.scheduler.set_seq(req, seq);
            }
            let prompt = self.engine_request(req)?.prompt.clone();
            let lookup_len = prompt.len() - prompt.len() % 4;
            if lookup_len == 0 {
                continue;
            }
            let Some(hit) = self.prefix_cache.lookup(&prompt[..lookup_len]) else {
                continue;
            };
            let seq = self.engine_request(req)?.seq;
            if let Some(owner) = self.checkpoint_owner(hit.matched_tokens) {
                self.pool.fork_sequence(owner, seq)?;
            }
            self.scheduler.set_cursor(req, hit.matched_tokens);
        }

        // --- 2. Build the batch (preemption + admission inside). ---
        let free = self.free_kv_tokens();
        let batch = self.scheduler.build_batch(free);
        self.last_preempted = self.scheduler.take_preempted();
        if batch.is_empty() {
            self.last_batch = None;
            return Ok(None);
        }

        let mut row_reqs: Vec<RequestId> = Vec::with_capacity(batch.n_seqs());
        row_reqs.extend(batch.decode.iter().map(|r| r.req));
        row_reqs.extend(batch.prefill.iter().map(|r| r.req));

        // --- 4. PLE prefetch hint (advisory, never blocks). ---
        let drafts: Vec<u32> = row_reqs
            .iter()
            .filter_map(|r| self.engine_request(*r).ok())
            .flat_map(|r| r.generated.iter().copied())
            .collect();
        if !drafts.is_empty() {
            self.ple_queue.hint_tokens(&drafts);
        }

        // --- 5. Speculative draft pages for decode rows (DFlash2). ---
        // BranchingTree16 reserves the full 16-node tree window (the tree
        // drafts its slots in the pool's speculative region); Off drafts
        // nothing; FlatChain keeps the adaptive window.
        let draft_window = match self.config.speculative_mode {
            SpeculativeMode::Off => 0,
            SpeculativeMode::FlatChain => self.window.active_window,
            SpeculativeMode::BranchingTree16 => MAX_TREE_NODES,
        };
        for row in batch.decode.iter() {
            let need = draft_window.saturating_sub(self.pool_drafted(row.seq));
            if need > 0 {
                self.pool.propose_draft(row.seq, need)?;
            }
        }

        // --- 6. Execute the step. ---
        let produced = self.backend.execute_step(&batch, &self.plan, &self.ple_vec)?;
        if produced.len() != row_reqs.len() {
            return Err(EngineError::RowCountMismatch {
                got: produced.len(),
                expected: row_reqs.len(),
            });
        }
        self.step_index += 1;

        // --- 7. Consume rows: KV commit/trim, grammar, generation. ---
        let mut outcome = StepOutcome::default();
        let mut idx = 0usize;
        for row in batch.decode.iter() {
            let tok = produced[idx];
            idx += 1;
            match self.config.speculative_mode {
                SpeculativeMode::BranchingTree16 => {
                    self.consume_decode_row_tree(row, tok, &mut outcome)?
                }
                _ => self.consume_decode_row(row, tok, &mut outcome)?,
            }
        }
        for row in batch.prefill.iter() {
            let tok = produced[idx];
            idx += 1;
            self.consume_prefill_row(row, tok, &mut outcome)?;
        }

        // --- 8. DFlash2 adaptive window update (acceptance-fraction proxy
        // for the wall-clock model; never raw acceptance alone). ---
        let proposed = batch.decode.len().max(1) * draft_window;
        let accepted: usize = outcome.accepted_drafts.iter().sum();
        let cost_ratio = 1.0 / (draft_window.max(1) as f32);
        self.window.observe(proposed, accepted, cost_ratio);

        // --- 9. Finished-seq detection + prefix-cache insert. ---
        self.detect_finished(&mut outcome);
        self.insert_prefix_chunks(&outcome.finished);

        self.last_batch = Some(batch);
        Ok(Some(outcome))
    }

    fn pool_drafted(&self, seq: SeqId) -> usize {
        self.pool.seq(seq).map(|s| s.drafted).unwrap_or(0)
    }

    /// Grammar-mask one sampled token: `tok` when allowed, else the lowest
    /// allowed id. The old code built a vocab-sized logits vector, applied
    /// the mask into it and discarded the result; only `is_allowed` ever
    /// decided the sample, so the vector was dead work (~1 MB per row per
    /// step at vocab 248k).
    fn grammar_sample(&self, tok: u32) -> u32 {
        if self.mask.is_allowed(tok) {
            tok
        } else {
            first_allowed(&self.mask)
        }
    }

    /// The KV seq of a live request whose committed token count matches
    /// `matched_tokens` — the fork owner for a prefix-cache hit. `None` when
    /// no live seq carries that checkpoint depth.
    fn checkpoint_owner(&self, matched_tokens: usize) -> Option<SeqId> {
        self.requests
            .iter()
            .filter(|r| r.seq != NO_SEQ)
            .find(|r| {
                self.pool
                    .seq(r.seq)
                    .map(|s| s.token_len == matched_tokens)
                    .unwrap_or(false)
            })
            .map(|r| r.seq)
    }

    fn consume_decode_row(&mut self, row: &DecodeRow, tok: u32, outcome: &mut StepOutcome) -> Result<(), EngineError> {
        let drafted = self.pool_drafted(row.seq);
        // DFlash2 verify: the target token is always accepted; a
        // deterministic fraction of the drafts is accepted too
        // (`step_index % divisor`, divisor 0 = pure target-token stepping).
        let accept = if self.config.draft_accept_divisor == 0 || drafted == 0 {
            0
        } else {
            ((self.step_index as usize) % self.config.draft_accept_divisor).min(drafted)
        };
        // Rollback trims the rejected draft tail (frees its pages); then the
        // target token drafts one slot and commits. Net: token_len grows by
        // `accept + 1` and page bookkeeping stays exact (the pool's
        // commit/rollback contract).
        self.pool.rollback_speculative(row.seq, accept.min(drafted))?;
        self.pool.propose_draft(row.seq, 1)?;
        self.pool.commit_tokens(row.seq, 1)?;

        // Grammar mask over the sampled token.
        let sampled = self.grammar_sample(tok);

        let req = self.engine_request_mut(row.req)?;
        req.generated.push(sampled);
        outcome.tokens.push(sampled);
        outcome.accepted_drafts.push(accept);
        outcome.decode_rows += 1;
        Ok(())
    }

    /// Branching-tree decode row (Wave 8 Slice C): build the 16-node
    /// [`DFlash2Tree`] from the backend's deterministic drafts (strictly
    /// inline/zero-alloc), verify it greedily against the target's per-slot
    /// argmax, roll the rejected speculative tail back through
    /// [`PagedKvPool::rollback_speculative`] (exact page-boundary and GDN
    /// ping-pong behaviour), then draft + commit the winning path
    /// contiguously per the outcome's `kv_compact_map`.
    ///
    /// Falls back to the flat-chain row when the backend has no tree
    /// drafter (`propose_tree_candidates` returns `None`).
    fn consume_decode_row_tree(
        &mut self,
        row: &DecodeRow,
        tok: u32,
        outcome: &mut StepOutcome,
    ) -> Result<(), EngineError> {
        let anchor = self.anchor_token(row.req)?;
        let Some(candidates) = self.backend.propose_tree_candidates(anchor, MAX_TREE_NODES) else {
            return self.consume_decode_row(row, tok, outcome);
        };
        let tree = DFlash2Tree::build_branching(anchor, &candidates, MAX_TREE_NODES);
        let argmax = self.backend.verify_tree_argmax(&tree, std::slice::from_ref(&tok));
        let tout = tree.verify_greedy(&argmax);
        let committed = tout.committed_len as usize; // accepted drafts + bonus

        // Grammar-mask the bonus target token (the accepted drafts already
        // matched the target argmax at their slots).
        let bonus = self.grammar_sample(tout.bonus_token);

        // KV: drop the whole rejected speculative window (frees its pages,
        // no parity flip at accepted_len 0), then draft + commit the winning
        // path. `kv_compact_map[k] == k` by construction, so committed token
        // `k` lands on contiguous KV slot `token_len + k` and the single
        // `commit_tokens` call flips GDN ping-pong parity exactly once.
        self.pool.rollback_speculative(row.seq, 0)?;
        self.pool.propose_draft(row.seq, committed)?;
        self.pool.commit_tokens(row.seq, committed)?;

        self.stats.tree_rounds += 1;
        if accepted_off_rank1_spine(&tree, &tout) {
            self.stats.tree_branch_recoveries += 1;
        }

        let req = self.engine_request_mut(row.req)?;
        for &t in &tout.committed_tokens[..committed - 1] {
            req.generated.push(t);
            outcome.tokens.push(t);
        }
        req.generated.push(bonus);
        outcome.tokens.push(bonus);
        outcome.accepted_drafts.push(committed - 1);
        outcome.decode_rows += 1;
        Ok(())
    }

    /// The tree anchor: the request's last committed token (generated tail,
    /// else prompt tail).
    fn anchor_token(&self, req: RequestId) -> Result<u32, EngineError> {
        let er = self.engine_request(req)?;
        Ok(er.generated.last().or(er.prompt.last()).copied().unwrap_or(0))
    }

    fn consume_prefill_row(&mut self, row: &PrefillRow, tok: u32, outcome: &mut StepOutcome) -> Result<(), EngineError> {
        // Commit the prompt tokens up to the chunk end into KV. The pool's
        // committed length must already equal `chunk_start` (fresh seq = 0,
        // forked seq = the checkpoint depth, resumed seq = previous chunk
        // end); commit exactly the difference.
        let target = row.chunk_start + row.tokens.len();
        let committed = self.pool.seq(row.seq).map(|s| s.token_len).unwrap_or(0);
        let need = target.saturating_sub(committed + self.pool_drafted(row.seq));
        if need > 0 {
            self.pool.propose_draft(row.seq, need)?;
        }
        let drafted = self.pool_drafted(row.seq);
        if drafted > 0 {
            self.pool.commit_tokens(row.seq, drafted)?;
        }
        self.scheduler.mark_prefilled(row.req, row.tokens.len());

        let sampled = self.grammar_sample(tok);

        let req = self.engine_request_mut(row.req)?;
        req.generated.push(sampled);
        outcome.tokens.push(sampled);
        outcome.prefill_rows += 1;
        Ok(())
    }

    fn detect_finished(&mut self, outcome: &mut StepOutcome) {
        let mut finished: Vec<RequestId> = Vec::new();
        for er in self.requests.iter_mut() {
            if er.finished {
                continue;
            }
            if er.generated.len() >= er.max_new {
                er.finished = true;
                finished.push(er.req);
                // The engine's generated-token count is the single source of
                // truth; mirror it into the scheduler's phase machine.
                self.scheduler.mark_finished(er.req);
            }
        }
        outcome.finished = finished;
    }

    /// Insert every 4-token chunk of each request's token stream (prompt +
    /// generated) into the prefix cache, checkpointing every chunk boundary
    /// with the owning seq's live GDN parity and ring cursor.
    ///
    /// A finished request's stream and seq parity are frozen, so its last
    /// insert (on the step it finished, listed in `just_finished`) already
    /// wrote the final checkpoints; re-hashing it every step was O(all-time
    /// tokens) per step in a long-running daemon.
    fn insert_prefix_chunks(&mut self, just_finished: &[RequestId]) {
        let snapshot: Vec<(SeqId, Vec<u32>)> = self
            .requests
            .iter()
            .filter(|r| !r.finished || just_finished.contains(&r.req))
            .map(|r| {
                (
                    r.seq,
                    r.prompt.iter().chain(r.generated.iter()).copied().collect(),
                )
            })
            .collect();
        for (seq, tokens) in snapshot {
            let parity = self.pool.seq(seq).map(|s| s.gdn_ping_pong).unwrap_or(0);
            let mut parent = ferrite_kv::prefix_cache::ROOT_HASH;
            let mut pos = 0usize;
            for chunk in tokens.chunks_exact(4) {
                let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
                pos += 4;
                let cp = ferrite_kv::Checkpoint {
                    token_end: pos,
                    gdn_ping_pong: parity,
                    ring_cursor: pos % self.config.ring_capacity,
                };
                self.prefix_cache.insert_chunk(parent, arr, pos, Some(cp));
                parent = ferrite_kv::chunk_hash(parent, &arr);
            }
        }
    }
}

/// Sentinel seq before admission.
const NO_SEQ: SeqId = u32::MAX;

/// Outcome of one engine step.
#[derive(Clone, Debug, Default, Serialize)]
pub struct StepOutcome {
    /// Sampled tokens, one per scheduled row (decode rows first).
    pub tokens: Vec<u32>,
    /// DFlash2 accepted-draft counts per decode row.
    pub accepted_drafts: Vec<usize>,
    /// Requests that finished this step.
    pub finished: Vec<RequestId>,
    pub decode_rows: usize,
    pub prefill_rows: usize,
}

fn first_allowed(mask: &GrammarMask) -> u32 {
    (0..mask.vocab_size() as u32).find(|&t| mask.is_allowed(t)).unwrap_or(0)
}

/// Wave 8 Slice C: `true` when the accepted winning path contains a node
/// that is NOT on the tree's pure rank-1 left spine (node 0, then each
/// node's first child in node order). That is a rank-2 branch recovery:
/// the flat chain truncates at the rank-1 miss and can never make it.
/// Zero-alloc: the spine is a fixed `[u8; MAX_TREE_NODES]` on the stack.
fn accepted_off_rank1_spine(tree: &DFlash2Tree, outcome: &TreeVerifyOutcome) -> bool {
    let mut spine = [u8::MAX; MAX_TREE_NODES];
    let mut len = 0usize;
    let mut cur: i8 = -1; // virtual root
    loop {
        let Some(c) = (0..tree.n_nodes as usize).find(|&c| tree.nodes[c].parent == cur) else {
            break;
        };
        spine[len] = c as u8;
        len += 1;
        cur = c as i8;
    }
    (0..outcome.accepted_len as usize)
        .any(|k| !spine[..len].contains(&outcome.accepted_node_indices[k]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::SchedulerConfig;
    use ferrite_kv::NO_PAGE;

    /// Tiny deterministic config: 2 trunk layers, small vocab, no DFlash2.
    /// `cpu_ref_layer_step` needs n_v_heads * 128 == hidden for its HC
    /// write, so 1 head x 128 = 128.
    fn tiny_cfg() -> Qwen4ModelConfig {
        Qwen4ModelConfig {
            n_layers: 2,
            hidden_size: 128,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 64,
            hc_count: 2,
            n_experts: 8,
            experts_top_k: 2,
            n_k_heads: 1,
            n_v_heads: 1,
            ple_layer: 1,
            dflash2_layers: 0,
            vocab_size: 64,
            rope_theta: 1.0e7,
        }
    }

    fn tiny_engine() -> FerriteEngine<DryRunBackend> {
        let cfg = tiny_cfg();
        FerriteEngine::new(
            cfg.clone(),
            EngineConfig { kv_pages: 64, ..EngineConfig::tiny() },
            SchedulerConfig::default(),
            DryRunBackend::new(&cfg),
        )
    }

    /// Page-bookkeeping exactness: every live seq's page table holds exactly
    /// `ceil((token_len + drafted) / block_size)` slots, every referenced
    /// page has refcount >= 1, and total refcounts equal total table slots.
    fn assert_page_accounting_exact<B: ExecutionBackend>(engine: &FerriteEngine<B>) {
        let block = engine.pool.block_size();
        let mut total_refs = 0usize;
        let mut live_seqs: Vec<SeqId> = Vec::new();
        for er in engine.requests.iter() {
            if er.seq == NO_SEQ {
                continue;
            }
            let st = engine.pool.seq(er.seq).expect("live seq");
            let expect_slots = (st.token_len + st.drafted).div_ceil(block);
            assert_eq!(
                st.page_table.len(),
                expect_slots,
                "seq {:?} page slots != ceil((token_len+drafted)/block)",
                er.req
            );
            assert_eq!(st.ring_cursor, st.token_len % engine.config.ring_capacity);
            for &page in &st.page_table {
                assert_ne!(page, NO_PAGE, "every slot is backed");
                assert!(engine.pool.page_refcount(page) >= 1, "referenced page is alive");
                total_refs += 1;
            }
            live_seqs.push(er.seq);
        }
        // Every pool seq must belong to a live request (no orphan seqs).
        for idx in 0..engine.pool.n_seqs() {
            let seq = idx as SeqId;
            assert!(
                live_seqs.contains(&seq),
                "pool seq {seq} is orphaned (no live request owns it)"
            );
        }
        let in_use_refs: usize = (0..engine.pool.n_pages())
            .map(|p| engine.pool.page_refcount(p as u32) as usize)
            .sum();
        assert_eq!(
            in_use_refs, total_refs,
            "pool refcounts == page-table slots (no leaked or double-counted pages)"
        );
        assert!(
            engine.pool.n_pages_in_use() <= engine.pool.n_pages(),
            "pool never over-allocates"
        );
    }

    #[test]
    fn dryrun_backend_is_deterministic_and_advances() {
        let cfg = tiny_cfg();
        let plan = DecodeGraphPlan::compile(&cfg, 1, false);
        let batch = StepBatch {
            decode: vec![crate::scheduler::DecodeRow { req: RequestId(0), seq: 0 }],
            prefill: vec![],
            t_tokens: 1,
        };
        let mut a = DryRunBackend::new(&cfg);
        let mut b = DryRunBackend::new(&cfg);
        for _ in 0..3 {
            let ta = a.execute_step(&batch, &plan, &[]).unwrap();
            let tb = b.execute_step(&batch, &plan, &[]).unwrap();
            assert_eq!(ta, tb, "same backend state must replay identically");
            assert_eq!(ta.len(), 1);
        }
        assert_eq!(a.steps(), 3);
        assert_ne!(
            a.execute_step(&batch, &plan, &[]).unwrap(),
            DryRunBackend::new(&cfg).execute_step(&batch, &plan, &[]).unwrap(),
            "the recurrent state moves: step 4 differs from a fresh replay"
        );
    }

    #[test]
    fn engine_end_to_end_four_concurrent_requests() {
        let mut engine = tiny_engine();
        let shared: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 18];
        let a = engine.submit_request(shared.clone(), 3, 0);
        let b = engine.submit_request(vec![21, 22, 23, 24], 3, 0);
        let c = engine.submit_request(vec![31, 32, 33, 34, 35, 36], 2, 0);
        let d = engine.submit_request(vec![41, 42], 4, 0);

        // Run to completion; every step must keep exact page accounting.
        let mut steps = 0usize;
        loop {
            let done = [a, b, c, d]
                .iter()
                .all(|r| engine.scheduler.phase(*r) == Some(crate::scheduler::RequestPhase::Finished));
            if done {
                break;
            }
            assert!(steps < 200, "generation must terminate");
            let outcome = engine.step_once().unwrap();
            assert!(outcome.is_some(), "a schedulable step exists while requests run");
            assert_page_accounting_exact(&engine);
            steps += 1;
        }
        assert!(steps > 0);

        // Generated lengths match max_new_tokens exactly.
        for (req, max) in [(a, 3usize), (b, 3), (c, 2), (d, 4)] {
            let er = engine.requests.iter().find(|r| r.req == req).unwrap();
            assert_eq!(er.generated.len(), max, "request {req:?} generated exactly max_new");
            assert!(er.finished);
        }
        // Zero errors is the absence of panics/Err above; confirm the step
        // counter and the compiled plan agree with the config.
        assert_eq!(engine.step_count() as usize, steps);
        // 2-layer plan: PLE prefetch (1) + 5 launches/layer x 2 + PLE inject
        // (1) + LM head (1) + step advance (1) = 14 (no DFlash2 block).
        assert_eq!(engine.plan().counts.total_launches, 1 + 2 * 5 + 1 + 1 + 1);
        // No request was lost: all four finished inside the pool budget.
        assert_eq!(engine.requests.len(), 4);
    }

    #[test]
    fn prefix_cache_reuse_forks_the_shared_prompt_prefix() {
        let mut engine = tiny_engine();
        let shared: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 18];
        // A is a prefill-only request (max_new 0): it commits its 8-token
        // prompt, finishes, and leaves its seq at token_len == 8 — the exact
        // checkpoint depth B's lookup will hit. Its chunks reach the cache
        // with checkpoints at 4 and 8.
        let a = engine.submit_request(shared.clone(), 0, 0);
        while engine.scheduler.phase(a) != Some(crate::scheduler::RequestPhase::Finished) {
            assert!(engine.step_once().unwrap().is_some());
        }
        assert!(!engine.prefix_cache.is_empty(), "A's chunks are cached");
        let a_seq = engine.requests.iter().find(|r| r.req == a).unwrap().seq;
        assert_eq!(engine.pool.seq(a_seq).unwrap().token_len, 8);

        // B shares A's full 8-token prompt prefix plus two extra tokens.
        let mut b_prompt = shared.clone();
        b_prompt.extend_from_slice(&[91, 92]);
        let b = engine.submit_request(b_prompt, 1, 0);
        // Step 1: lookup hits A's chain at 8 tokens -> cursor advanced and
        // B's seq forked from A (shared pages, refcounts bumped), then the
        // uncached tail commits on top.
        engine.step_once().unwrap();
        let er_b = engine.requests.iter().find(|r| r.req == b).unwrap();
        assert_ne!(er_b.seq, NO_SEQ, "B got a KV seq at admission");
        let st_b = engine.pool.seq(er_b.seq).unwrap();
        assert_eq!(st_b.token_len, 10, "B resumes at 8 (fork) and commits its 2-token tail");
        let st_a = engine.pool.seq(a_seq).unwrap();
        assert_eq!(&st_b.page_table[..2], &st_a.page_table[..], "shared prefix pages are the fork's");
        for &page in &st_b.page_table[..2] {
            assert_eq!(engine.pool.page_refcount(page), 2, "forked prefix pages are shared");
        }
        // B's first prefill chunk must start AFTER the matched prefix.
        let batch = engine.last_batch().unwrap();
        let b_row = batch.prefill.iter().find(|p| p.req == b).expect("B prefills its tail");
        assert_eq!(b_row.chunk_start, 8, "matched prefix skipped");
        assert_eq!(b_row.tokens, vec![91, 92], "only the uncached tail is recomputed");
        // Run B to completion; page accounting stays exact across the fork.
        while engine.scheduler.phase(b) != Some(crate::scheduler::RequestPhase::Finished) {
            assert!(engine.step_once().unwrap().is_some());
        }
        assert_page_accounting_exact(&engine);
    }

    #[test]
    fn speculative_rollback_and_commit_keep_page_counts_exact() {
        // divisor 2: drafts alternate between 0 and 1 accepted tokens, so
        // the rollback/commit cycle runs both branches across steps. The
        // DFlash2 depth of 2 keeps the draft window at 2 (window 1 would cap
        // the acceptance at 0 and never exercise the rollback branch).
        let mut cfg = tiny_cfg();
        cfg.dflash2_layers = 2;
        let mut engine = FerriteEngine::new(
            cfg.clone(),
            EngineConfig { draft_accept_divisor: 2, ..EngineConfig::tiny() },
            SchedulerConfig::default(),
            DryRunBackend::new(&cfg),
        );
        let r = engine.submit_request(vec![1, 2, 3, 4], 6, 0);
        // Prefill step.
        let out = engine.step_once().unwrap().expect("prefill step");
        assert_eq!(out.prefill_rows, 1);
        assert_eq!(out.decode_rows, 0);
        // Decode steps: every step commits exactly 1 + accept tokens and
        // the page table stays exact.
        let mut accepted_total = 0usize;
        let mut steps = 0usize;
        while engine.scheduler.phase(r) != Some(crate::scheduler::RequestPhase::Finished) {
            let out = engine.step_once().unwrap().expect("decode step");
            assert_eq!(out.decode_rows, 1);
            accepted_total += out.accepted_drafts[0];
            assert_page_accounting_exact(&engine);
            steps += 1;
        }
        let er = engine.requests.iter().find(|x| x.req == r).unwrap();
        assert_eq!(er.generated.len(), 6);
        // The deterministic acceptance rule fired at least once across the
        // run (step indices hit both residues).
        assert!(accepted_total > 0, "draft acceptance exercised");
        assert!(steps <= 8, "6 tokens in <= 8 steps with drafts");
    }

    #[test]
    fn gfx1201_aql_backend_descriptor_holds_tape_control_and_budget() {
        use crate::VramBudgetPlan;
        let budget = VramBudgetPlan {
            total_vram_bytes: 32 * 1024 * 1024 * 1024,
            headroom_bytes: 0,
            fixed_overhead_bytes: 0,
            resident_weights_bytes: 0,
            host_ram_ple_bytes: 0,
            elastic_kv_bytes: 1024,
            max_kv_tokens_i8: 0,
            max_kv_tokens_i4r: 0,
            zero_spilled_experts: true,
        };
        let mut backend = Gfx1201AqlBackend::new(budget, 8);
        assert!(backend.tape.is_empty());
        let batch = StepBatch {
            decode: vec![
                crate::scheduler::DecodeRow { req: RequestId(0), seq: 3 },
                crate::scheduler::DecodeRow { req: RequestId(1), seq: 4 },
            ],
            prefill: vec![],
            t_tokens: 2,
        };
        backend.prepare_control(&batch, 7, 5);
        assert_eq!(backend.control.step_index, 7);
        assert_eq!(backend.control.batch_tokens, 2);
        assert_eq!(backend.control.num_seqs_decode, 2);
        assert_eq!(backend.control.draft_window, 5);
        assert_eq!(&backend.control.seq_pos[..2], &[3, 4]);
        assert_eq!(backend.budget.zero_spilled_experts, true);
    }

    // ------------------------------------------------------------------
    // Wave 8 Slice C: SpeculativeMode::BranchingTree16 wiring
    // ------------------------------------------------------------------

    /// 16-node tree from 3 top-2 candidate positions (2 + 4 + 8 nodes).
    /// Node layout (DFS-preorder): roots 0 (rank-1) / 1 (rank-2); children
    /// of 0 = 2, 3; of 1 = 4, 5; depth-3 = 6..13.
    const TREE_CANDIDATES: [(u32, f32, u32, f32); 3] = [
        (21, 0.90, 22, 0.40),
        (23, 0.80, 24, 0.35),
        (25, 0.70, 26, 0.30),
    ];

    /// Target decisions for the rank-2 recovery scenario: the depth-1
    /// rank-1 draft (21) misses, the rank-2 draft (22) hits, its rank-2
    /// child (24) hits, and the depth-3 children miss so the walk ends
    /// with the bonus target token 61 at slot 12. Winning path = [1, 5],
    /// committed = [22, 24, 61] — 3 tokens per round.
    fn rank2_recovery_argmax() -> [u32; MAX_TREE_NODES] {
        let mut argmax = [0u32; MAX_TREE_NODES];
        argmax[0] = 60;
        argmax[1] = 22;
        argmax[5] = 24;
        argmax[12] = 61;
        argmax
    }

    fn tree_engine(cfg: &Qwen4ModelConfig, backend: DryRunBackend) -> FerriteEngine<DryRunBackend> {
        let mut engine = FerriteEngine::new(
            cfg.clone(),
            EngineConfig {
                kv_pages: 64,
                speculative_mode: SpeculativeMode::BranchingTree16,
                ..EngineConfig::tiny()
            },
            SchedulerConfig::default(),
            backend,
        );
        engine.mask.allow_all();
        engine
    }

    #[test]
    fn branching_tree16_recovers_rank2_branch_and_beats_flat_chain() {
        let mut cfg = tiny_cfg();
        cfg.dflash2_layers = 2;
        let backend =
            DryRunBackend::new(&cfg).with_tree_drafting(TREE_CANDIDATES, rank2_recovery_argmax());
        let mut engine = tree_engine(&cfg, backend);
        let r = engine.submit_request(vec![1, 2, 3, 4], 6, 0);
        engine.step_once().unwrap().expect("prefill step");

        let mut rounds = 0usize;
        while engine.scheduler.phase(r) != Some(crate::scheduler::RequestPhase::Finished) {
            let out = engine.step_once().unwrap().expect("tree decode step");
            assert_eq!(out.decode_rows, 1);
            assert_eq!(out.tokens.len(), 3, "2 recovered drafts + bonus per round");
            assert_eq!(out.accepted_drafts, vec![2]);
            assert_page_accounting_exact(&engine);
            rounds += 1;
        }
        assert_eq!(rounds, 2, "6 tokens in 2 rounds at 3 tokens/round");
        assert_eq!(engine.stats.tree_rounds, 2);
        assert!(engine.stats.tree_branch_recoveries >= 1, "rank-2 branch recovery counted");
        let er = engine.requests.iter().find(|x| x.req == r).unwrap();
        // First token is the prefill step's target token (sum 10 % vocab);
        // then two rank-2-recovery rounds of [22, 24, bonus 61].
        assert_eq!(er.generated, vec![10, 22, 24, 61, 22, 24, 61]);

        // Identical target decisions through FlatChain (divisor 0: the flat
        // chain truncates at the depth-1 rank-1 miss and accepts nothing):
        // exactly 1 token per step, so 5 decode steps after the prefill
        // token for 6 total.
        let mut flat = FerriteEngine::new(
            cfg.clone(),
            EngineConfig { kv_pages: 64, ..EngineConfig::tiny() },
            SchedulerConfig::default(),
            DryRunBackend::new(&cfg),
        );
        assert_eq!(flat.config.speculative_mode, SpeculativeMode::FlatChain);
        let f = flat.submit_request(vec![1, 2, 3, 4], 6, 0);
        flat.step_once().unwrap().expect("prefill step");
        let mut flat_steps = 0usize;
        while flat.scheduler.phase(f) != Some(crate::scheduler::RequestPhase::Finished) {
            let out = flat.step_once().unwrap().expect("flat decode step");
            assert_eq!(out.tokens.len(), 1, "flat chain commits 1 token/step here");
            flat_steps += 1;
        }
        assert_eq!(flat_steps, 5);
        assert_eq!(flat.stats.tree_rounds, 0);
        assert!(
            engine.stats.tree_rounds < flat_steps as u64,
            "tree commits more tokens/round than the flat chain"
        );
    }

    #[test]
    fn branching_tree16_partial_acceptance_across_pos_31_to_32_keeps_pool_exact() {
        let mut cfg = tiny_cfg();
        cfg.dflash2_layers = 2;
        let backend =
            DryRunBackend::new(&cfg).with_tree_drafting(TREE_CANDIDATES, rank2_recovery_argmax());
        let mut engine = tree_engine(&cfg, backend);
        // 28-token prompt = 4 full pages; the prefill bonus token lands at
        // position 28, so the first tree round commits tokens 29..31 and
        // the second crosses pos 31->32 with partial acceptance.
        let prompt: Vec<u32> = (1..=28u32).collect();
        let r = engine.submit_request(prompt, 6, 0);
        engine.step_once().unwrap().expect("prefill step");
        let seq = engine.requests.iter().find(|x| x.req == r).unwrap().seq;
        let parity_after_prefill = engine.pool.seq(seq).unwrap().gdn_ping_pong;
        assert_eq!(engine.pool.seq(seq).unwrap().token_len, 28);
        assert_eq!(engine.pool.seq(seq).unwrap().page_table.len(), 7);

        engine.step_once().unwrap().expect("tree round 1");
        let st = engine.pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 31, "3 tokens committed (29..31)");
        assert_eq!(st.ring_cursor, 31 % engine.config.ring_capacity);
        assert_page_accounting_exact(&engine);

        engine.step_once().unwrap().expect("tree round 2 crosses 31->32");
        let st = engine.pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 34, "3 more tokens committed (32..34)");
        assert_eq!(st.page_table.len(), 9, "exactly ceil(34/4) page slots");
        assert_eq!(
            st.page_table.iter().filter(|&&p| p != NO_PAGE).count(),
            9,
            "every slot backed, no leaked pages"
        );
        assert_eq!(st.ring_cursor, 34 % engine.config.ring_capacity);
        assert_eq!(
            st.gdn_ping_pong,
            parity_after_prefill ^ 1 ^ 1,
            "one parity flip per committed tree round (two rounds = back to prefill parity)"
        );
        assert_page_accounting_exact(&engine);
        assert_eq!(engine.stats.tree_rounds, 2);
        assert_eq!(engine.stats.tree_branch_recoveries, 2);
    }

    #[test]
    fn speculative_mode_off_commits_one_token_and_fallback_preserves_flat() {
        let mut cfg = tiny_cfg();
        cfg.dflash2_layers = 2;

        // Off: no draft window is reserved and every decode step commits
        // exactly one token.
        let mut engine = FerriteEngine::new(
            cfg.clone(),
            EngineConfig {
                kv_pages: 64,
                speculative_mode: SpeculativeMode::Off,
                draft_accept_divisor: 3,
                ..EngineConfig::default()
            },
            SchedulerConfig::default(),
            DryRunBackend::new(&cfg),
        );
        let r = engine.submit_request(vec![1, 2, 3, 4], 5, 0);
        engine.step_once().unwrap().expect("prefill step");
        let seq = engine.requests.iter().find(|x| x.req == r).unwrap().seq;
        let mut last_len = engine.pool.seq(seq).unwrap().token_len;
        let mut steps = 0usize;
        while engine.scheduler.phase(r) != Some(crate::scheduler::RequestPhase::Finished) {
            let out = engine.step_once().unwrap().expect("off-mode decode step");
            assert_eq!(out.tokens.len(), 1, "Off commits exactly 1 token/step");
            let st = engine.pool.seq(seq).unwrap();
            assert_eq!(st.drafted, 0, "Off reserves no speculative drafts");
            assert_eq!(st.token_len, last_len + 1, "exactly +1 token per step");
            last_len = st.token_len;
            assert_page_accounting_exact(&engine);
            steps += 1;
        }
        assert_eq!(steps, 4, "4 decode steps after the prefill token for 5 total");
        assert_eq!(last_len, 8, "4 prompt + 4 committed decode tokens");

        // BranchingTree16 with a backend that has no tree drafter (the
        // default `propose_tree_candidates` returns None) must fall back to
        // the flat path: same generated length, zero tree rounds.
        let mut fallback = tree_engine(&cfg, DryRunBackend::new(&cfg));
        let f = fallback.submit_request(vec![1, 2, 3, 4], 5, 0);
        fallback.step_once().unwrap().expect("prefill step");
        let mut fb_steps = 0usize;
        while fallback.scheduler.phase(f) != Some(crate::scheduler::RequestPhase::Finished) {
            fallback.step_once().unwrap().expect("fallback decode step");
            fb_steps += 1;
        }
        assert_eq!(fb_steps, steps, "tree-mode-without-drafter matches flat stepping");
        assert_eq!(fallback.stats.tree_rounds, 0);
        assert_eq!(fallback.stats.tree_branch_recoveries, 0);

        // FlatChain default: every existing constructor path keeps the mode.
        assert_eq!(EngineConfig::default().speculative_mode, SpeculativeMode::FlatChain);
        assert_eq!(EngineConfig::tiny().speculative_mode, SpeculativeMode::FlatChain);
        assert_eq!(
            EngineConfig::default().with_speculative_mode(SpeculativeMode::Off).speculative_mode,
            SpeculativeMode::Off
        );
        assert_eq!(EngineStats::default(), EngineStats { tree_rounds: 0, tree_branch_recoveries: 0 });
    }
}