//! Continuous-batch scheduler: priority bands, chunked prefill, decode-first
//! ordering and graceful preemption when the paged KV pool is full.
//!
//! The scheduler owns request bookkeeping only — no GPU, no HTTP (ADR 0001).
//! Ordering enforces the `StepBatch` split invariant: decode rows come first,
//! prefill rows second, so the GDN split (recurrent rows vs chunked prefill
//! rows) keeps one contiguous row range per kind.

use serde::Serialize;

/// Default concurrent-sequence budget (`max_num_seqs`).
pub const DEFAULT_MAX_NUM_SEQS: usize = 4;
/// Hard cap on `max_num_seqs` (the QSA kernel tape is built for bs <= 8).
pub const MAX_NUM_SEQS_CAP: usize = 8;
/// Default chunked-prefill quantum in tokens.
pub const DEFAULT_CHUNKED_PREFILL_QUANTUM: usize = 512;

/// Scheduler tuning knobs. `max_num_seqs` is clamped to `1..=8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SchedulerConfig {
    /// Maximum sequences running concurrently (default 4, cap 8).
    pub max_num_seqs: usize,
    /// Tokens of one prompt a prefill row may carry per step.
    pub chunked_prefill_quantum: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: DEFAULT_MAX_NUM_SEQS,
            chunked_prefill_quantum: DEFAULT_CHUNKED_PREFILL_QUANTUM,
        }
    }
}

impl SchedulerConfig {
    /// Clamp `max_num_seqs` into `1..=MAX_NUM_SEQS_CAP` and enforce
    /// `chunked_prefill_quantum >= 1`.
    pub fn normalized(mut self) -> Self {
        self.max_num_seqs = self.max_num_seqs.clamp(1, MAX_NUM_SEQS_CAP);
        self.chunked_prefill_quantum = self.chunked_prefill_quantum.max(1);
        self
    }
}

/// Priority band of a request. Higher values run first; ties break FIFO.
pub type PriorityBand = i32;

/// One active decode row: a sequence consuming exactly one KV page slot per
/// step (the DFlash2 bonus-token contract keeps it at one token per step).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DecodeRow {
    pub req: RequestId,
    /// KV pool sequence backing this row.
    pub seq: u32,
}

/// One prefill chunk row: `tokens[chunk_start .. chunk_start + len]`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PrefillRow {
    pub req: RequestId,
    pub seq: u32,
    pub chunk_start: usize,
    pub tokens: std::vec::Vec<u32>,
}

/// The batch handed to the execution backend for one step.
///
/// Invariant: `decode` rows come first, `prefill` rows
/// second, so the GDN split sees one contiguous row range per kind.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StepBatch {
    /// Active decode rows, in scheduling order.
    pub decode: std::vec::Vec<DecodeRow>,
    /// Prefill chunk rows, in scheduling order.
    pub prefill: std::vec::Vec<PrefillRow>,
    /// Total token count `T` this step must process (decode + prefill).
    pub t_tokens: usize,
}

impl StepBatch {
    /// `true` when the batch carries no rows at all.
    pub fn is_empty(&self) -> bool {
        self.decode.is_empty() && self.prefill.is_empty()
    }

    /// Number of sequences scheduled this step.
    pub fn n_seqs(&self) -> usize {
        self.decode.len() + self.prefill.len()
    }
}

/// Engine-level request handle returned by `submit_request`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct RequestId(pub u64);

/// Where a request sits in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum RequestPhase {
    /// Waiting for KV capacity / a scheduling slot.
    Waiting,
    /// Admitted: prefilling (chunked) or decoding.
    Running,
    /// Finished: `max_new_tokens` emitted or an explicit stop.
    Finished,
}

#[derive(Clone, Debug)]
struct RequestState {
    req: RequestId,
    seq: Option<u32>,
    tokens: std::vec::Vec<u32>,
    cursor: usize,
    max_new: usize,
    done_new: usize,
    priority: PriorityBand,
    phase: RequestPhase,
}

/// Continuous-batch scheduler over priority bands with chunked prefill,
/// decode-first ordering and graceful preemption.
#[derive(Clone, Debug)]
pub struct ContinuousBatchScheduler {
    config: SchedulerConfig,
    requests: std::vec::Vec<RequestState>,
    next_request_id: u64,
    /// Requests preempted by the most recent `build_batch` call (engine
    /// frees their KV pages and drops them from the active set).
    preempted: std::vec::Vec<RequestId>,
}

impl ContinuousBatchScheduler {
    /// Scheduler with explicit config (normalized: `max_num_seqs` clamped to
    /// `1..=8`, quantum >= 1).
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config: config.normalized(),
            requests: std::vec::Vec::new(),
            next_request_id: 0,
            preempted: std::vec::Vec::new(),
        }
    }

    /// Scheduler with default config (4 seqs, 512-token prefill quantum).
    pub fn new_default() -> Self {
        Self::new(SchedulerConfig::default())
    }

    pub const fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Register a new request. Returns its [`RequestId`]; the request starts
    /// in [`RequestPhase::Waiting`].
    pub fn submit(
        &mut self,
        prompt_tokens: std::vec::Vec<u32>,
        max_new_tokens: usize,
        priority: PriorityBand,
    ) -> RequestId {
        let req = RequestId(self.next_request_id);
        self.next_request_id += 1;
        self.requests.push(RequestState {
            req,
            seq: None,
            tokens: prompt_tokens,
            cursor: 0,
            max_new: max_new_tokens,
            done_new: 0,
            priority,
            phase: RequestPhase::Waiting,
        });
        req
    }

    /// Attach the KV-pool sequence a request was admitted with.
    pub fn set_seq(&mut self, req: RequestId, seq: u32) {
        if let Some(st) = self.requests.iter_mut().find(|s| s.req == req) {
            st.seq = Some(seq);
        }
    }

    /// Phase of one request.
    pub fn phase(&self, req: RequestId) -> Option<RequestPhase> {
        self.requests.iter().find(|s| s.req == req).map(|s| s.phase)
    }

    /// `(RequestId, phase)` pairs in submission order (engine admission scan).
    pub fn phase_of_all(&self) -> std::vec::Vec<(RequestId, RequestPhase)> {
        self.requests.iter().map(|s| (s.req, s.phase)).collect()
    }

    /// Set the prefill cursor to `pos` (idempotent: only moves forward).
    /// Used when a prefix-cache hit proves `pos` tokens already computed.
    pub fn set_cursor(&mut self, req: RequestId, pos: usize) {
        if let Some(st) = self.requests.iter_mut().find(|s| s.req == req) {
            st.cursor = st.cursor.max(pos);
        }
    }

    /// Requests preempted by the most recent `build_batch` (empty otherwise).
    pub fn take_preempted(&mut self) -> std::vec::Vec<RequestId> {
        std::mem::take(&mut self.preempted)
    }

    /// Mark a prefill row's chunk consumed: advances the cursor by the
    /// chunk length and flips the request to [`RequestPhase::Running`] when
    /// the prompt is exhausted.
    pub fn mark_prefilled(&mut self, req: RequestId, chunk_len: usize) {
        if let Some(st) = self.requests.iter_mut().find(|s| s.req == req) {
            st.cursor = (st.cursor + chunk_len).min(st.tokens.len());
            if st.cursor >= st.tokens.len() {
                st.phase = RequestPhase::Running;
            }
        }
    }

    /// Record `n` decoded tokens for one running request. Returns `true` when
    /// the request just finished (`done_new >= max_new`).
    pub fn record_decode(&mut self, req: RequestId, n: usize) -> bool {
        let Some(st) = self.requests.iter_mut().find(|s| s.req == req) else {
            return false;
        };
        st.done_new += n;
        if st.done_new >= st.max_new {
            st.phase = RequestPhase::Finished;
            return true;
        }
        false
    }

    /// Force a request to [`RequestPhase::Finished`] (the engine's
    /// finished-seq detection is the single source of truth; `record_decode`
    /// counts engine-confirmed tokens).
    pub fn mark_finished(&mut self, req: RequestId) {
        if let Some(st) = self.requests.iter_mut().find(|s| s.req == req) {
            st.phase = RequestPhase::Finished;
        }
    }

    /// Build the batch for one step.
    ///
    /// - Preempts the lowest-priority running request (graceful: cursor and
    ///   phase reset, KV pages stay with the pool until the engine frees
    ///   them) while free KV capacity cannot back even one page of progress.
    /// - Admits waiting requests in priority-band order (FIFO within a band)
    ///   while slots and KV budget remain.
    /// - Orders decode rows before prefill rows (GDN
    ///   split invariant).
    ///
    /// `free_kv_tokens` is the pool's free token capacity
    /// (`(n_pages - in_use) * block_size`) as computed by the engine before
    /// the step.
    pub fn build_batch(&mut self, free_kv_tokens: usize) -> StepBatch {
        self.preempted.clear();
        let block = 4; // one page = 4 tokens; the smallest unit of progress
        let mut free = free_kv_tokens;

        // --- Graceful preemption while the pool cannot back progress. ---
        // Cheapest progress = one page for the lowest-priority running seq.
        while free < block {
            let victim = self
                .requests
                .iter()
                .enumerate()
                .filter(|(_, s)| s.phase == RequestPhase::Running && s.seq.is_some())
                .min_by(|(_, a), (_, b)| {
                    a.priority
                        .cmp(&b.priority) // lowest priority first
                        .then(a.req.cmp(&b.req)) // FIFO tie-break
                });
            let Some((idx, _)) = victim else { break };
            let st = &mut self.requests[idx];
            st.phase = RequestPhase::Waiting;
            st.cursor = 0; // recompute on resume (no swap buffer; prefix cache softens)
            self.preempted.push(st.req);
            // The victim's pages are freed by the engine after this call;
            // treat them as available so admission can proceed this step.
            free += block;
        }

        // --- Admission of waiting requests, priority bands first. ---
        let running = self
            .requests
            .iter()
            .filter(|s| s.phase == RequestPhase::Running)
            .count();
        let mut budget = self.config.max_num_seqs.saturating_sub(running);
        let mut admitted = std::vec::Vec::new();
        if budget > 0 {
            let mut order: std::vec::Vec<usize> = self
                .requests
                .iter()
                .enumerate()
                .filter(|(_, s)| s.phase == RequestPhase::Waiting)
                .map(|(i, _)| i)
                .collect();
            order.sort_by(|&a, &b| {
                let (pa, pb) = (&self.requests[a], &self.requests[b]);
                pb.priority
                    .cmp(&pa.priority) // higher band first
                    .then(a.cmp(&b)) // FIFO within a band
            });
            for i in order {
                if budget == 0 || free < block {
                    break;
                }
                let st = &self.requests[i];
                let remaining = st.tokens.len().saturating_sub(st.cursor);
                let pages_needed = remaining.div_ceil(block);
                let need_tokens = pages_needed * block;
                if need_tokens > free {
                    continue; // try a cheaper request
                }
                free -= need_tokens;
                budget -= 1;
                admitted.push(i);
            }
        }
        for &i in &admitted {
            self.requests[i].phase = RequestPhase::Running;
        }

        // --- Assemble the batch: decode rows first, prefill rows second. ---
        let mut batch = StepBatch::default();
        for st in self.requests.iter() {
            if st.phase != RequestPhase::Running {
                continue;
            }
            let seq = st.seq.expect("running request has a seq");
            if st.cursor >= st.tokens.len() {
                batch.decode.push(DecodeRow { req: st.req, seq });
            } else {
                let quantum = self.config.chunked_prefill_quantum;
                let start = st.cursor;
                let end = start.saturating_add(quantum).min(st.tokens.len());
                batch.prefill.push(PrefillRow {
                    req: st.req,
                    seq,
                    chunk_start: start,
                    tokens: st.tokens[start..end].to_vec(),
                });
            }
        }
        batch.t_tokens = batch.decode.len() + batch.prefill.iter().map(|p| p.tokens.len()).sum::<usize>();
        batch
    }
}

// ---------------------------------------------------------------------------
// Wave 12 Slice C: zero-alloc M=16 MoE token-to-expert bucketer.
// ---------------------------------------------------------------------------

/// WMMA tile height `M` for the grouped MoE kernels
/// (`ferrite_wmma_moe_trellis_grouped_m16` / `ferrite_wmma_moe_w4nl_down_grouped_m16`).
pub const MOE_TILE_M: usize = 16;
/// Qwen4-35B-A3B routed expert count.
pub const MOE_N_EXPERTS: usize = 256;
/// Qwen4-35B-A3B router top-k.
pub const MOE_TOP_K: usize = 8;

/// Flattened `M=16` tile-group packing produced by [`MoeExpertBucketer`] and
/// consumed by the grouped WMMA MoE kernels.
///
/// Layout: group `g` owns expert `grp_exp_ids[g]` and `grp_counts[g]`
/// (`1..=16`) valid token slots. The per-group tile rows
/// `grp_tok_ids[g*16 .. g*16+16]`, `grp_slots[...]` and `grp_weights[...]`
/// carry the valid rows first; rows past `grp_counts[g]` repeat the last
/// valid slot so every row reads real activations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupedMoeDescriptor {
    /// Expert ID per tile group.
    pub grp_exp_ids: std::vec::Vec<i32>,
    /// Valid token slots per tile group (`1..=16`).
    pub grp_counts: std::vec::Vec<u32>,
    /// `[n_groups * 16]` token indices (padded with the last valid token).
    pub grp_tok_ids: std::vec::Vec<i32>,
    /// `[n_groups * 16]` original slot indices `tok * top_k + k`.
    pub grp_slots: std::vec::Vec<i32>,
    /// `[n_groups * 16]` router weights aligned with `grp_slots`.
    pub grp_weights: std::vec::Vec<f32>,
}

impl GroupedMoeDescriptor {
    /// Number of `M=16` tile groups.
    pub fn n_groups(&self) -> usize {
        self.grp_exp_ids.len()
    }

    /// Total valid token slots across all groups (must equal `T * top_k`).
    pub fn total_slots(&self) -> usize {
        self.grp_counts.iter().map(|&c| c as usize).sum()
    }

    /// Average valid tokens per `M=16` group — the WMMA tile efficiency
    /// metric (16.0 is a perfectly packed tape).
    pub fn mean_fill(&self) -> f32 {
        if self.grp_exp_ids.is_empty() {
            0.0
        } else {
            self.total_slots() as f32 / self.n_groups() as f32
        }
    }
}

/// Zero-steady-state-allocation counting-sort bucketer that packs routed
/// `(expert_ids, weights)` for `T` tokens × `top_k` into `M=16` tile groups.
///
/// `new` pre-allocates every scratch buffer and the descriptor for the
/// worst-case split (one token per group); `bucket_into` then runs in
/// `O(T * top_k)` with zero heap allocations. Experts with more than 16
/// tokens split cleanly into multiple `M=16` groups.
pub struct MoeExpertBucketer {
    n_experts: usize,
    top_k: usize,
    counts: std::vec::Vec<u32>,
    group_start: std::vec::Vec<u32>,
    cursor: std::vec::Vec<u32>,
    sorted_slots: std::vec::Vec<u32>,
    desc: GroupedMoeDescriptor,
}

impl MoeExpertBucketer {
    /// Pre-allocate scratch + descriptor for batches up to `max_tokens`.
    pub fn new(max_tokens: usize, n_experts: usize, top_k: usize) -> Self {
        assert!(n_experts > 0 && top_k > 0, "n_experts and top_k must be positive");
        let max_slots = max_tokens * top_k;
        let mut desc = GroupedMoeDescriptor::default();
        // Worst case: 1 valid token per group -> n_groups <= max_slots and
        // padded tile rows <= max_slots * MOE_TILE_M.
        desc.grp_exp_ids.reserve(max_slots);
        desc.grp_counts.reserve(max_slots);
        desc.grp_tok_ids.reserve(max_slots * MOE_TILE_M);
        desc.grp_slots.reserve(max_slots * MOE_TILE_M);
        desc.grp_weights.reserve(max_slots * MOE_TILE_M);
        Self {
            n_experts,
            top_k,
            counts: std::vec![0; n_experts],
            group_start: std::vec![0; n_experts + 1],
            cursor: std::vec![0; n_experts],
            sorted_slots: std::vec![0; max_slots],
            desc,
        }
    }

    /// The packing produced by the most recent [`Self::bucket_into`].
    pub fn descriptor(&self) -> &GroupedMoeDescriptor {
        &self.desc
    }

    /// Counting-sort `n_tokens * top_k` slots by expert and emit `M=16`
    /// groups into the reusable descriptor. Zero heap allocations after
    /// `new` (for batches within `max_tokens`).
    ///
    /// Contract: `expert_ids.len() >= n_tokens * top_k`,
    /// `weights.len() >= n_tokens * top_k`, every expert id in
    /// `0..n_experts`, and `n_tokens * top_k <=` the constructor's
    /// `max_tokens * top_k`.
    pub fn bucket_into(
        &mut self,
        expert_ids: &[i32],
        weights: &[f32],
        n_tokens: usize,
    ) {
        let total = n_tokens * self.top_k;
        assert!(
            expert_ids.len() >= total && weights.len() >= total,
            "bucket_into: need {total} expert ids and weights for {n_tokens} tokens x top_k {} ({} ids, {} weights)",
            self.top_k,
            expert_ids.len(),
            weights.len()
        );
        assert!(
            self.sorted_slots.len() >= total,
            "bucket_into: {n_tokens} tokens exceed the bucketer capacity"
        );
        // 1. Count tokens per expert.
        self.counts.fill(0);
        for s in 0..total {
            let e = expert_ids[s] as usize;
            assert!(e < self.n_experts, "bucket_into: expert id {e} out of range");
            self.counts[e] += 1;
        }
        // 2. Prefix-sum starts + counting-sort slot indices by expert.
        self.group_start[0] = 0;
        for e in 0..self.n_experts {
            self.group_start[e + 1] = self.group_start[e] + self.counts[e];
            self.cursor[e] = self.group_start[e];
        }
        for s in 0..total {
            let e = expert_ids[s] as usize;
            self.sorted_slots[self.cursor[e] as usize] = s as u32;
            self.cursor[e] += 1;
        }
        // 3. Emit M=16 groups (chunk each expert's sorted run cleanly).
        let d = &mut self.desc;
        d.grp_exp_ids.clear();
        d.grp_counts.clear();
        d.grp_tok_ids.clear();
        d.grp_slots.clear();
        d.grp_weights.clear();
        for e in 0..self.n_experts {
            let c = self.counts[e] as usize;
            let base = self.group_start[e] as usize;
            let mut off = 0;
            while off < c {
                let n = (c - off).min(MOE_TILE_M);
                d.grp_exp_ids.push(e as i32);
                d.grp_counts.push(n as u32);
                for m in 0..MOE_TILE_M {
                    // Rows past `n` repeat the last valid slot (padded rows
                    // still read real activations on the GPU).
                    let slot = self.sorted_slots[base + off + m.min(n - 1)] as usize;
                    d.grp_slots.push(slot as i32);
                    d.grp_tok_ids.push((slot / self.top_k) as i32);
                    d.grp_weights.push(weights[slot]);
                }
                off += n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_and_clamps() {
        let c = SchedulerConfig::default();
        assert_eq!(c.max_num_seqs, 4);
        assert_eq!(c.chunked_prefill_quantum, 512);
        let n = SchedulerConfig { max_num_seqs: 99, chunked_prefill_quantum: 0 }
            .normalized();
        assert_eq!(n.max_num_seqs, MAX_NUM_SEQS_CAP, "clamped to the bs-8 cap");
        assert_eq!(n.chunked_prefill_quantum, 1, "quantum floor is 1");
    }

    #[test]
    fn decode_rows_come_before_prefill_rows() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_num_seqs: 4,
            chunked_prefill_quantum: 4,
        });
        // Req A finishes prefill -> decode row. Req B mid-prefill -> prefill row.
        let a = sched.submit(vec![1, 2, 3, 4], 2, 0);
        let b = sched.submit(vec![5, 6, 7, 8, 9, 10, 11, 12], 2, 0);
        sched.set_seq(a, 0);
        sched.set_seq(b, 1);
        sched.mark_prefilled(a, 4);
        let batch = sched.build_batch(64);
        assert_eq!(batch.decode.len(), 1);
        assert_eq!(batch.prefill.len(), 1);
        assert_eq!(batch.decode[0].req, a, "the fully prefilled request decodes");
        assert_eq!(batch.prefill[0].req, b);
        assert_eq!(batch.prefill[0].chunk_start, 0);
        assert_eq!(batch.prefill[0].tokens, vec![5, 6, 7, 8]);
        // T = decode tokens (1) + prefill chunk tokens (4).
        assert_eq!(batch.t_tokens, 5);
        assert_eq!(batch.n_seqs(), 2);
        assert!(!batch.is_empty());
    }

    #[test]
    fn chunked_prefill_quantum_splits_long_prompts() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_num_seqs: 4,
            chunked_prefill_quantum: 4,
        });
        let r = sched.submit((0..10u32).collect(), 1, 0);
        sched.set_seq(r, 0);
        let b1 = sched.build_batch(64);
        assert_eq!(b1.prefill.len(), 1);
        assert_eq!(b1.prefill[0].tokens.len(), 4, "quantum caps the chunk");
        sched.mark_prefilled(r, 4);
        let b2 = sched.build_batch(64);
        assert_eq!(b2.prefill[0].chunk_start, 4);
        assert_eq!(b2.prefill[0].tokens, vec![4, 5, 6, 7]);
        sched.mark_prefilled(r, 4);
        let b3 = sched.build_batch(64);
        assert_eq!(b3.prefill[0].chunk_start, 8);
        assert_eq!(b3.prefill[0].tokens, vec![8, 9], "tail chunk is short");
        sched.mark_prefilled(r, 2);
        let b4 = sched.build_batch(64);
        assert!(b4.prefill.is_empty(), "prompt exhausted -> decode row");
        assert_eq!(b4.decode.len(), 1);
    }

    #[test]
    fn priority_bands_order_admission_and_tie_break_fifo() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_num_seqs: 2,
            chunked_prefill_quantum: 512,
        });
        let low = sched.submit(vec![1, 2, 3, 4], 1, 0);
        let high = sched.submit(vec![5, 6, 7, 8], 1, 10);
        let high2 = sched.submit(vec![9, 10, 11, 12], 1, 10);
        sched.set_seq(low, 0);
        sched.set_seq(high, 1);
        sched.set_seq(high2, 2);
        let batch = sched.build_batch(64);
        // Only 2 slots: the two priority-10 requests win, FIFO order.
        let mut ids: Vec<RequestId> = batch.decode.iter().map(|d| d.req).collect();
        ids.extend(batch.prefill.iter().map(|p| p.req));
        assert_eq!(ids, vec![high, high2], "higher band first, FIFO within band");
        assert_eq!(sched.phase(low), Some(RequestPhase::Waiting));
    }

    #[test]
    fn kv_full_preempts_lowest_priority_and_frees_capacity() {
        // Pool fully consumed by one running decode seq (8 tokens, 2 pages);
        // a new high-priority request needs one page.
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_num_seqs: 4,
            chunked_prefill_quantum: 512,
        });
        let running = sched.submit(vec![1, 2, 3, 4, 5, 6, 7, 8], 4, 0);
        let urgent = sched.submit(vec![9, 10, 11, 12], 2, 5);
        sched.set_seq(running, 0);
        sched.set_seq(urgent, 1);
        // Finish the running request's prefill so it becomes a decode row.
        sched.mark_prefilled(running, 8);
        // Free capacity = 0: the pool cannot back even one page of progress
        // -> preempt the only (lowest-priority) running request.
        let batch = sched.build_batch(0);
        assert_eq!(sched.take_preempted(), vec![running], "lowest priority yields");
        assert_eq!(sched.phase(running), Some(RequestPhase::Waiting));
        assert_eq!(sched.phase(urgent), Some(RequestPhase::Running));
        assert!(batch.decode.is_empty(), "the preempted decode row left the batch");
        assert_eq!(batch.prefill.len(), 1);
        assert_eq!(batch.prefill[0].req, urgent);
        // Graceful: the preempted request restarts from token 0. Once the
        // engine frees its 2 pages (8 tokens), it is re-admitted with the
        // urgent request in the same step.
        let batch2 = sched.build_batch(8);
        assert!(sched.take_preempted().is_empty());
        assert_eq!(sched.phase(running), Some(RequestPhase::Running));
        assert_eq!(sched.phase(urgent), Some(RequestPhase::Running));
        let restarted = batch2
            .prefill
            .iter()
            .find(|p| p.req == running)
            .expect("preempted request re-admitted");
        assert_eq!(restarted.chunk_start, 0, "graceful preemption restarts at token 0");
    }

    #[test]
    fn max_num_seqs_cap_is_eight() {
        let mut sched = ContinuousBatchScheduler::new(SchedulerConfig {
            max_num_seqs: 64,
            chunked_prefill_quantum: 512,
        });
        assert_eq!(sched.config().max_num_seqs, 8);
        let mut reqs = Vec::new();
        for i in 0..12u32 {
            let r = sched.submit(vec![i, i, i, i], 1, 0);
            sched.set_seq(r, i);
            reqs.push(r);
        }
        let batch = sched.build_batch(1024);
        assert_eq!(batch.n_seqs(), 8, "admission stops at the cap");
        assert_eq!(
            reqs.iter().filter(|r| sched.phase(**r) == Some(RequestPhase::Waiting)).count(),
            4
        );
    }

    #[test]
    fn record_decode_finishes_at_max_new_tokens() {
        let mut sched = ContinuousBatchScheduler::new_default();
        let r = sched.submit(vec![1, 2, 3, 4], 3, 0);
        sched.set_seq(r, 0);
        sched.mark_prefilled(r, 4);
        assert!(!sched.record_decode(r, 1));
        assert!(!sched.record_decode(r, 1));
        assert!(sched.record_decode(r, 1), "third token finishes");
        assert_eq!(sched.phase(r), Some(RequestPhase::Finished));
    }

    // -- Wave 12 Slice C: MoeExpertBucketer ---------------------------------

    /// Deterministic pseudo-routing: slot `s = tok * TOP_K + k` goes to a
    /// spread-out expert with a distinct weight.
    fn synth_routing(t: usize) -> (Vec<i32>, Vec<f32>) {
        let total = t * MOE_TOP_K;
        let expert_ids: Vec<i32> =
            (0..total).map(|s| ((s * 31 + (s / MOE_TOP_K) * 7) % MOE_N_EXPERTS as usize) as i32)
                .collect();
        let weights: Vec<f32> = (0..total).map(|s| 0.001 + s as f32 * 0.002).collect();
        (expert_ids, weights)
    }

    #[test]
    fn bucketer_is_a_bijection_over_every_slot() {
        let t = 37usize;
        let total = t * MOE_TOP_K;
        let (expert_ids, weights) = synth_routing(t);
        let mut b = MoeExpertBucketer::new(64, MOE_N_EXPERTS, MOE_TOP_K);
        b.bucket_into(&expert_ids, &weights, t);
        let d = b.descriptor();
        assert_eq!(d.total_slots(), total, "every slot lands in some group");
        assert_eq!(d.grp_tok_ids.len(), d.n_groups() * MOE_TILE_M);
        assert_eq!(d.grp_slots.len(), d.grp_tok_ids.len());
        assert_eq!(d.grp_weights.len(), d.grp_tok_ids.len());
        let mut seen = vec![0u32; total];
        for g in 0..d.n_groups() {
            let cnt = d.grp_counts[g] as usize;
            assert!((1..=MOE_TILE_M).contains(&cnt), "group count in 1..=16");
            for m in 0..cnt {
                let i = g * MOE_TILE_M + m;
                let slot = d.grp_slots[i] as usize;
                seen[slot] += 1;
                assert_eq!(d.grp_exp_ids[g] as usize, expert_ids[slot] as usize,
                           "group expert matches the slot's routed expert");
                assert_eq!(d.grp_tok_ids[i] as usize, slot / MOE_TOP_K,
                           "tile row carries the slot's token index");
                assert_eq!(d.grp_weights[i], weights[slot], "tile row carries the slot weight");
            }
            // Padding rows repeat the last valid slot.
            for m in cnt..MOE_TILE_M {
                let i = g * MOE_TILE_M + m;
                assert_eq!(d.grp_slots[i], d.grp_slots[g * MOE_TILE_M + cnt - 1],
                           "padded rows repeat the last valid slot");
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "every (tok, k) slot appears EXACTLY once");
    }

    #[test]
    fn hot_expert_35_slots_splits_into_16_16_3() {
        // 35 slots routed to expert 7 (4 full tokens + 3 extra k-slots), the
        // rest spread over cold experts that never collide with 7.
        let t = 40usize;
        let total = t * MOE_TOP_K;
        let mut expert_ids = vec![0i32; total];
        let mut weights = vec![0f32; total];
        let mut hot = 0usize;
        for s in 0..total {
            if hot < 35 {
                expert_ids[s] = 7;
                hot += 1;
            } else {
                expert_ids[s] = (10 + s % (MOE_N_EXPERTS - 10)) as i32;
            }
            weights[s] = s as f32 * 0.01;
        }
        let mut b = MoeExpertBucketer::new(64, MOE_N_EXPERTS, MOE_TOP_K);
        b.bucket_into(&expert_ids, &weights, t);
        let d = b.descriptor();
        let hot_groups: Vec<u32> = (0..d.n_groups())
            .filter(|&g| d.grp_exp_ids[g] == 7)
            .map(|g| d.grp_counts[g])
            .collect();
        assert_eq!(hot_groups, vec![16, 16, 3], "35 hot slots split cleanly");
        assert_eq!(d.total_slots(), total);
    }

    #[test]
    fn bucketer_never_reallocates_after_startup() {
        let mut b = MoeExpertBucketer::new(128, MOE_N_EXPERTS, MOE_TOP_K);
        // Warm up at full size so every Vec has reached its steady capacity.
        let (expert_ids, weights) = synth_routing(128);
        b.bucket_into(&expert_ids, &weights, 128);
        let caps = |b: &MoeExpertBucketer| {
            (
                b.desc.grp_exp_ids.capacity(),
                b.desc.grp_counts.capacity(),
                b.desc.grp_tok_ids.capacity(),
                b.desc.grp_slots.capacity(),
                b.desc.grp_weights.capacity(),
                b.counts.capacity(),
                b.group_start.capacity(),
                b.cursor.capacity(),
                b.sorted_slots.capacity(),
            )
        };
        let before = caps(&b);
        for t in [1usize, 16, 64, 128, 7] {
            let (e, w) = synth_routing(t);
            b.bucket_into(&e, &w, t);
        }
        assert_eq!(caps(&b), before, "zero steady-state reallocations");
    }

    #[test]
    fn mean_fill_quantifies_tile_efficiency() {
        // Deterministic slot->expert map: T=16 gives 128 distinct experts
        // (1 slot/group), T=64 gives 2 slots/expert, T=128 gives 4.
        let mut b = MoeExpertBucketer::new(128, MOE_N_EXPERTS, MOE_TOP_K);
        let mut prev_fill = 0.0f32;
        for (t, expect_groups, expect_fill) in [(16usize, 128usize, 1.0f32), (64, 256, 2.0), (128, 256, 4.0)] {
            let total = t * MOE_TOP_K;
            let expert_ids: Vec<i32> = (0..total).map(|s| (s % MOE_N_EXPERTS) as i32).collect();
            let weights: Vec<f32> = vec![1.0; total];
            b.bucket_into(&expert_ids, &weights, t);
            let d = b.descriptor();
            assert_eq!(d.n_groups(), expect_groups, "T={t} group count");
            assert_eq!(d.total_slots(), total);
            assert!((d.mean_fill() - expect_fill).abs() < 1e-6,
                    "T={t} mean fill {} != {expect_fill}", d.mean_fill());
            assert!(d.mean_fill() >= prev_fill);
            prev_fill = d.mean_fill();
        }
        // Perfect packing: 16 tokens x top_k 8 = 128 slots all on one expert
        // -> 8 full M=16 groups -> mean fill 16.0 (top_k divides MOE_TILE_M,
        // so every expert count is a multiple of top_k).
        let mut b2 = MoeExpertBucketer::new(16, MOE_N_EXPERTS, MOE_TOP_K);
        let expert_ids = vec![3i32; 16 * MOE_TOP_K];
        let weights = vec![0.5f32; 16 * MOE_TOP_K];
        b2.bucket_into(&expert_ids, &weights, 16);
        assert_eq!(b2.descriptor().n_groups(), 8);
        assert!(b2.descriptor().grp_counts.iter().all(|&c| c == 16));
        assert_eq!(b2.descriptor().mean_fill(), 16.0);
    }
}