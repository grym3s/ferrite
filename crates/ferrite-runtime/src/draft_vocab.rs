//! Wave 75A / Wave 91 — Reduced Draft Vocabulary (`24K base + 4K dynamic context`) for DFlash2.
//!
//! Reference design from Basalt (`draft_ctx.hpp`, `draft_vocab.cpp`,
//! `dflash2_vocab.hpp`, `data/draft-vocab/qwen4-mtp.txt`):
//! - A static frequency-ranked base vocabulary (24,000 token IDs for Qwen4-35B-A3B,
//!   filtered to `< vocab_size`, deduplicated, and sorted ascending for contiguous
//!   16-row DRAM runs in `draft_head_u2_topk_r4_listed`).
//! - A dynamic context ring [`DraftCtx`] of `4,096` spare rows (`-1` when empty)
//!   that captures tokens the base vocabulary lacks: the latest distinct tokens
//!   from the prompt (up to `prompt_cap = 3,072`), plus anchor, accepted draft, and
//!   missed target tokens from decoding, with FIFO ring eviction on wrap.
//! - The combined `[base..., ctx_ring..., -1 pad...]` ID table (padded to a
//!   multiple of 16, `<= 28,160` i32s, ~110 KiB) is uploaded to device memory
//!   (initially once, and incrementally for dirty context spans thereafter) so the
//!   listed draft-head kernel scores ~28,096 rows instead of all 248,077 rows of
//!   `dflash.draft_head.weight` while target verification remains 100% exact.

/// Embedded frequency-ranked 24,000-token base vocabulary for Qwen4-35B-A3B.
pub const QWEN4_MTP_TXT: &str = include_str!("../data/qwen4-mtp.txt");

/// Default number of dynamic context ring rows appended after the base list.
pub const DRAFT_CTX_CAP: usize = 4096;

/// Maximum distinct non-base tokens a single prompt takes in [`DraftCtx`],
/// leaving at least `DRAFT_CTX_CAP - DRAFT_CTX_PROMPT_CAP` rows free for decode.
pub const DRAFT_CTX_PROMPT_CAP: usize = 3072;

/// Chunk alignment required by the 16-row listed draft-head kernels.
pub const DRAFT_VOCAB_ALIGN: usize = 16;

/// Upper bound on the padded listed table length (`24000 + 4096 = 28096 <= 28160`).
pub const DRAFT_VOCAB_MAX_LISTED: usize = 28_160;

/// Dirty ring slice(s) produced by [`DraftCtx::stage_dirty`] for incremental H2D upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyUpload {
    /// True when the full table `[0..n_listed]` (base + ctx + padding) must be uploaded.
    pub full_table: bool,
    /// True when the entire context region `[ctx_offset..n_listed]` must be uploaded.
    pub full_ctx: bool,
    /// Contiguous ring spans `(ring_start, count)` when `!(full_table || full_ctx)`.
    pub spans: [(usize, usize); 2],
    /// Number of valid entries in `spans` (0, 1, or 2).
    pub num_spans: usize,
}

impl DirtyUpload {
    pub const NONE: Self = Self {
        full_table: false,
        full_ctx: false,
        spans: [(0, 0); 2],
        num_spans: 0,
    };

    pub fn is_empty(&self) -> bool {
        !self.full_table && !self.full_ctx && self.num_spans == 0
    }
}

/// Host-side dynamic context ring tracking non-base tokens used by the active
/// conversation (`0` = unscored, `1` = in base list, `2` = in context ring).
#[derive(Clone, Debug)]
pub struct DraftCtx {
    scored: Vec<u8>,
    ring: Vec<i32>,
    cap: usize,
    prompt_cap: usize,
    at: u64,
    sent: u64,
    dirty_all_ctx: bool,
}

impl DraftCtx {
    /// Construct a context ring for `vocab_size` tokens given the `base` token IDs.
    /// Out-of-bounds base IDs are ignored.
    pub fn new(vocab_size: usize, base: &[i32], cap: usize, prompt_cap: usize) -> Self {
        let mut scored = vec![0u8; vocab_size];
        for &id in base {
            if id >= 0 && (id as usize) < vocab_size {
                scored[id as usize] = 1;
            }
        }
        let prompt_cap = prompt_cap.min(cap);
        Self {
            scored,
            ring: vec![-1i32; cap],
            cap,
            prompt_cap,
            at: 0,
            sent: 0,
            dirty_all_ctx: true,
        }
    }

    /// Ring capacity in rows.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Maximum distinct non-base tokens a single prompt takes.
    pub fn prompt_cap(&self) -> usize {
        self.prompt_cap
    }

    /// Total non-base tokens ever written into the ring since the last reset.
    pub fn noted_count(&self) -> u64 {
        self.at
    }

    /// Current contents of the context ring (`-1` for unused slots).
    pub fn ring(&self) -> &[i32] {
        &self.ring
    }

    /// Membership status for `token_id`: `0` unscored, `1` base, `2` context ring
    /// (returns `0` if out of bounds).
    pub fn status(&self, token_id: i32) -> u8 {
        if token_id < 0 {
            return 0;
        }
        self.scored.get(token_id as usize).copied().unwrap_or(0)
    }

    /// Clear all dynamic context rows (keeping the base list intact) and mark
    /// the full context region dirty so the next upload wipes stale device rows.
    pub fn reset(&mut self) {
        for &slot in &self.ring {
            if slot >= 0 && (slot as usize) < self.scored.len() {
                self.scored[slot as usize] = 0;
            }
        }
        self.ring.fill(-1);
        self.at = 0;
        self.sent = 0;
        self.dirty_all_ctx = true;
    }

    /// Note a single token (anchor, accepted draft, or missed target pick).
    /// Ignored if out of range `[0, vocab_size)`, already in base, or already in ring.
    pub fn note(&mut self, token_id: i32) {
        if self.cap == 0 || token_id < 0 {
            return;
        }
        let idx = token_id as usize;
        if idx >= self.scored.len() || self.scored[idx] != 0 {
            return;
        }
        let pos = (self.at as usize) % self.cap;
        let evicted = self.ring[pos];
        if evicted >= 0 && (evicted as usize) < self.scored.len() {
            self.scored[evicted as usize] = 0;
        }
        self.ring[pos] = token_id;
        self.scored[idx] = 2;
        self.at += 1;
    }

    /// Note a prompt slice: selects at most `prompt_cap` distinct unscored tokens
    /// nearest the end of the prompt and inserts them in chronological order so
    /// the most recent prompt tokens survive longest.
    pub fn note_prompt(&mut self, tokens: &[i32]) {
        if self.cap == 0 || self.prompt_cap == 0 || tokens.is_empty() {
            return;
        }
        let nv = self.scored.len();
        let mut from = 0usize;
        let mut distinct = 0usize;
        for i in (0..tokens.len()).rev() {
            let t = tokens[i];
            if t < 0 || (t as usize) >= nv || self.scored[t as usize] != 0 {
                continue;
            }
            if distinct == self.prompt_cap {
                from = i + 1;
                break;
            }
            self.scored[t as usize] = 3;
            distinct += 1;
        }
        for &t in &tokens[from..] {
            if t < 0 || (t as usize) >= nv || self.scored[t as usize] != 3 {
                continue;
            }
            self.scored[t as usize] = 0;
            self.note(t);
        }
    }

    /// Compute the ring spans written since the last committed upload.
    pub fn pending_upload(&self, base_uploaded: bool) -> DirtyUpload {
        if !base_uploaded {
            return DirtyUpload {
                full_table: true,
                full_ctx: false,
                spans: [(0, 0); 2],
                num_spans: 0,
            };
        }
        if self.dirty_all_ctx {
            return DirtyUpload {
                full_table: false,
                full_ctx: true,
                spans: [(0, 0); 2],
                num_spans: 0,
            };
        }
        let delta = self.at.saturating_sub(self.sent);
        if delta == 0 || self.cap == 0 {
            return DirtyUpload::NONE;
        }
        if delta >= self.cap as u64 {
            return DirtyUpload {
                full_table: false,
                full_ctx: true,
                spans: [(0, 0); 2],
                num_spans: 0,
            };
        }
        let n = delta as usize;
        let first = ((self.at - delta) % self.cap as u64) as usize;
        let n1 = n.min(self.cap - first);
        let mut spans = [(first, n1), (0, 0)];
        let mut num_spans = 1;
        if n > n1 {
            spans[1] = (0, n - n1);
            num_spans = 2;
        }
        DirtyUpload {
            full_table: false,
            full_ctx: false,
            spans,
            num_spans,
        }
    }

    /// Mark all currently noted rows as uploaded.
    pub fn mark_uploaded(&mut self) {
        self.sent = self.at;
        self.dirty_all_ctx = false;
    }
}

/// Complete listed draft vocabulary: filtered base tier + dynamic [`DraftCtx`] ring,
/// packed into a 16-aligned `i32` table ready for GPU upload.
#[derive(Clone, Debug)]
pub struct DraftVocab {
    vocab_size: usize,
    base_len: usize,
    n_listed: usize,
    ctx: DraftCtx,
    table: Vec<i32>,
    base_uploaded: bool,
}

impl DraftVocab {
    /// Load the embedded Qwen4 24K base vocabulary filtered to `< vocab_size`
    /// and sorted ascending, with `4,096` dynamic context rows (`prompt_cap = 3,072`).
    pub fn qwen4_default(vocab_size: usize) -> Self {
        let mut base = parse_base_vocab_text(QWEN4_MTP_TXT, vocab_size);
        base.sort_unstable();
        Self::from_base_ids(vocab_size, &base, DRAFT_CTX_CAP, DRAFT_CTX_PROMPT_CAP)
    }

    /// Construct a [`DraftVocab`] from an explicit base ID slice, filtering
    /// out-of-range IDs (`< 0` or `>= vocab_size`) and deduplicating in order.
    pub fn from_base_ids(
        vocab_size: usize,
        raw_base: &[i32],
        ctx_cap: usize,
        prompt_cap: usize,
    ) -> Self {
        let mut seen = vec![false; vocab_size];
        let mut base = Vec::with_capacity(raw_base.len());
        for &id in raw_base {
            if id >= 0 && (id as usize) < vocab_size && !seen[id as usize] {
                seen[id as usize] = true;
                base.push(id);
            }
        }
        let base_len = base.len();
        let raw_total = base_len + ctx_cap;
        let n_listed = raw_total.max(DRAFT_VOCAB_ALIGN).div_ceil(DRAFT_VOCAB_ALIGN) * DRAFT_VOCAB_ALIGN;
        let ctx = DraftCtx::new(vocab_size, &base, ctx_cap, prompt_cap);
        let mut table = vec![-1i32; n_listed];
        table[..base_len].copy_from_slice(&base);
        Self {
            vocab_size,
            base_len,
            n_listed,
            ctx,
            table,
            base_uploaded: false,
        }
    }

    /// Target vocabulary bound used to filter token IDs.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Number of static base token IDs at the head of the table.
    pub fn base_len(&self) -> usize {
        self.base_len
    }

    /// Offset in `i32` elements where the dynamic context ring begins.
    pub fn ctx_offset(&self) -> usize {
        self.base_len
    }

    /// Total 16-aligned length of the listed ID table (`base + ctx_cap + pad`).
    pub fn n_listed(&self) -> usize {
        self.n_listed
    }

    /// Number of 16-row chunks covered by the listed table (`n_listed / 16`).
    pub fn n_chunks(&self) -> usize {
        self.n_listed / DRAFT_VOCAB_ALIGN
    }

    /// Access the underlying context ring.
    pub fn ctx(&self) -> &DraftCtx {
        &self.ctx
    }

    /// Current host-side `[n_listed]` table (synced with `ctx`).
    pub fn table(&self) -> &[i32] {
        &self.table
    }

    /// Reset the dynamic context ring for a new conversation/generation.
    pub fn reset_ctx(&mut self) {
        self.ctx.reset();
        self.table[self.base_len..self.base_len + self.ctx.cap()].fill(-1);
    }

    /// Note a single token (`u32`) into the dynamic context ring.
    pub fn note_u32(&mut self, token_id: u32) {
        if let Ok(id) = i32::try_from(token_id) {
            self.ctx.note(id);
        }
    }

    /// Note a slice of tokens (`u32`) into the dynamic context ring.
    pub fn note_slice_u32(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.note_u32(tok);
        }
    }

    /// Note a prompt slice (`u32`) into the dynamic context ring.
    pub fn note_prompt_u32(&mut self, tokens: &[u32]) {
        let converted: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(-1))
            .collect();
        self.ctx.note_prompt(&converted);
    }

    /// Sync the host-side `table` with any dirty context rows and return the
    /// [`DirtyUpload`] plan (plus mark them uploaded once the caller stages/queues
    /// the H2D copies).
    pub fn take_dirty_upload(&mut self) -> DirtyUpload {
        let plan = self.ctx.pending_upload(self.base_uploaded);
        if !plan.is_empty() {
            let off = self.base_len;
            let cap = self.ctx.cap();
            self.table[off..off + cap].copy_from_slice(self.ctx.ring());
            self.base_uploaded = true;
            self.ctx.mark_uploaded();
        }
        plan
    }

    /// Force the next [`Self::take_dirty_upload`] to re-upload the entire table
    /// (for example after device buffer reallocation).
    pub fn invalidate_device_table(&mut self) {
        self.base_uploaded = false;
    }
}

/// Parse Basalt's whitespace-separated decimal token ID file, skipping `#`
/// comment lines, filtering IDs `>= vocab_size`, and preserving unique order.
pub fn parse_base_vocab_text(text: &str, vocab_size: usize) -> Vec<i32> {
    let mut seen = vec![false; vocab_size];
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for tok in trimmed.split_whitespace() {
            if let Ok(id) = tok.parse::<i32>()
                && id >= 0
                && (id as usize) < vocab_size
                && !seen[id as usize]
            {
                seen[id as usize] = true;
                out.push(id);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_embedded_vocab_is_valid_and_bounded() {
        const QWEN4_VOCAB: usize = 248_077;
        let dv = DraftVocab::qwen4_default(QWEN4_VOCAB);
        assert_eq!(dv.base_len(), 24_000);
        assert_eq!(dv.ctx().cap(), 4096);
        assert_eq!(dv.ctx().prompt_cap(), 3072);
        assert_eq!(dv.n_listed(), 28_096);
        assert_eq!(dv.n_listed() % DRAFT_VOCAB_ALIGN, 0);
        assert!(dv.n_listed() <= DRAFT_VOCAB_MAX_LISTED);
        assert_eq!(dv.n_chunks(), 1756);
        // Base tokens are sorted ascending, < 248_077, and unique; all ctx slots start at -1.
        assert!(dv.table()[..dv.base_len()].windows(2).all(|w| w[0] < w[1]));
        for &id in &dv.table()[..dv.base_len()] {
            assert!(id >= 0 && (id as usize) < QWEN4_VOCAB);
        }
        assert!(dv.table()[dv.base_len()..].iter().all(|&id| id == -1));
        // Mask token 248077 is rejected by DraftCtx.
        let mut dv = dv;
        dv.note_u32(248_077);
        assert_eq!(dv.ctx().noted_count(), 0);
    }

    #[test]
    fn bounds_filtering_and_base_deduplication() {
        let raw = [-5, 10, 20, 10, 99, 100, 150, 30, 20];
        let dv = DraftVocab::from_base_ids(100, &raw, 8, 4);
        assert_eq!(dv.base_len(), 4);
        assert_eq!(&dv.table()[..4], &[10, 20, 99, 30]);
        // 4 + 8 = 12 -> padded to 16.
        assert_eq!(dv.n_listed(), 16);
        assert!(dv.table()[4..].iter().all(|&x| x == -1));
    }

    #[test]
    fn ctx_deduplication_eviction_and_reinserts() {
        let mut dv = DraftVocab::from_base_ids(64, &[1, 2, 3], 4, 3);
        // Initial upload covers full table.
        let u0 = dv.take_dirty_upload();
        assert!(u0.full_table);
        assert!(dv.take_dirty_upload().is_empty());

        // Base tokens and out-of-bounds tokens are ignored.
        dv.note_u32(1);
        dv.note_u32(64);
        dv.note_u32(999);
        assert_eq!(dv.ctx().noted_count(), 0);
        assert!(dv.take_dirty_upload().is_empty());

        // Deduplicates repeated context tokens.
        dv.note_u32(10);
        dv.note_u32(10);
        dv.note_u32(11);
        dv.note_u32(12);
        assert_eq!(dv.ctx().noted_count(), 3);
        assert_eq!(dv.ctx().ring(), &[10, 11, 12, -1]);
        let u1 = dv.take_dirty_upload();
        assert!(!u1.full_table && !u1.full_ctx);
        assert_eq!(u1.num_spans, 1);
        assert_eq!(u1.spans[0], (0, 3));

        // Fill slot 3, then wrap and evict slot 0 (token 10), then slot 1 (token 11).
        dv.note_u32(13);
        dv.note_u32(14);
        assert_eq!(dv.ctx().status(10), 0); // evicted!
        assert_eq!(dv.ctx().status(14), 2);
        assert_eq!(dv.ctx().ring(), &[14, 11, 12, 13]);
        // Wrapped span: index 3 (len 1) and index 0 (len 1).
        let u2 = dv.take_dirty_upload();
        assert_eq!(u2.num_spans, 2);
        assert_eq!(u2.spans[0], (3, 1));
        assert_eq!(u2.spans[1], (0, 1));

        // Evicted token 10 can be re-noted once evicted.
        dv.note_u32(10);
        assert_eq!(dv.ctx().status(10), 2);
        assert_eq!(dv.ctx().status(11), 0);
        assert_eq!(dv.ctx().ring(), &[14, 10, 12, 13]);

        // Table mirrors ring at ctx_offset..ctx_offset+4.
        let _ = dv.take_dirty_upload();
        assert_eq!(&dv.table()[3..7], &[14, 10, 12, 13]);
    }

    #[test]
    fn prompt_cap_keeps_latest_distinct_in_order_and_reset_clears() {
        let mut dv = DraftVocab::from_base_ids(64, &[0, 1], 8, 3);
        let _ = dv.take_dirty_upload();

        // Prompt has base tokens (0, 1), OOB (64), duplicates, and 5 distinct non-base tokens:
        // [5, 0, 6, 7, 6, 8, 1, 9, 64, 8] -> latest 3 distinct unscored are {7, 9, 8}
        // inserted in chronological order from the cut point: [7, 8, 9] (WAIT: let's check!).
        // Walking backward: 8 (1), 9 (2), 8 (skip), 6 (stop? Wait: 7 is earlier!).
        // Let's trace backward:
        //   idx 9: 8 -> distinct=1
        //   idx 8: 64 -> OOB
        //   idx 7: 9 -> distinct=2
        //   idx 6: 1 -> base
        //   idx 5: 8 -> already marked 3
        //   idx 4: 6 -> distinct=3
        //   idx 3: 7 -> distinct == prompt_cap(3) -> from = 4!
        // Forward from idx 4: 6, (8 already marked at idx 5!), 9 -> [6, 8, 9].
        dv.note_prompt_u32(&[5, 0, 6, 7, 6, 8, 1, 9, 64, 8]);
        assert_eq!(dv.ctx().noted_count(), 3);
        assert_eq!(&dv.ctx().ring()[..4], &[6, 8, 9, -1]);

        // Reset clears ring and marks full context dirty for next upload.
        dv.reset_ctx();
        assert_eq!(dv.ctx().noted_count(), 0);
        assert_eq!(dv.ctx().status(6), 0);
        assert!(dv.ctx().ring().iter().all(|&x| x == -1));
        let u_reset = dv.take_dirty_upload();
        assert!(!u_reset.full_table && u_reset.full_ctx);
        assert!(dv.table()[2..].iter().all(|&x| x == -1));
    }

    #[test]
    fn overflow_wrap_falls_back_to_full_ctx_upload() {
        let mut dv = DraftVocab::from_base_ids(64, &[0], 4, 4);
        let _ = dv.take_dirty_upload();
        // Note 5 tokens (> cap 4) before uploading.
        for t in 10..15 {
            dv.note_u32(t);
        }
        let u = dv.take_dirty_upload();
        assert!(u.full_ctx);
        assert_eq!(&dv.table()[1..5], &[14, 11, 12, 13]);
    }
}
