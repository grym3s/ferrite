//! Paged KV pool: fixed `block_size`-token pages (`i8` / `i4r`), a free-list
//! allocator with `Vec<u32>` page refcounts, per-sequence [`SeqKvState`]
//! (page table, token length, GDN ping-pong parity bit, rolling conv/QSA-tail
//! ring cursor), speculative commit/rollback, and O(1)-per-page CoW
//! [`PagedKvPool::fork_sequence`].
//!
//! Physical page geometry is the paged kernel's consumer contract:
//! `k_pages_i8 [n_pages, 2, 4, 256]` (`kernels/hip/gfx1201/ferrite_attn_qsa_decode.hip:12`).
//! The pool owns page bookkeeping only — no GPU, no HTTP (ADR 0001).

use serde::Serialize;

use crate::{KvDtype, QsaKvGeometry};

/// Physical KV page identifier.
pub type PageId = u32;
/// Sequence identifier handed out by [`PagedKvPool::new_seq`].
pub type SeqId = u32;

/// Page-table slot marking "no physical page yet".
pub const NO_PAGE: PageId = u32::MAX;

/// Fixed geometry shared by every page of one pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PageLayout {
    /// Row encoding of every page (`I8` or `I4R` in production).
    pub dtype: KvDtype,
    /// Tokens per page (4 for Qwen4-35B-A3B QSA KV).
    pub block_size: usize,
    /// Bytes of one page across all QSA layers:
    /// `QsaKvGeometry::bytes_per_token() * block_size`.
    pub bytes_per_page: usize,
}

/// Per-sequence KV state owned by [`PagedKvPool`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeqKvState {
    /// `page_table[i]` = page holding tokens `[i * block_size, (i + 1) * block_size)`.
    /// Slots past the drafted region are [`NO_PAGE`].
    pub page_table: Vec<PageId>,
    /// Committed token count. The tail page may be partially filled.
    pub token_len: usize,
    /// GDN ping-pong parity bit: which state plane holds the live GDN state.
    /// Mirrors `ferrite_step_advance_v1` (`kernels/hip/gfx1201/ferrite_step_advance.hip:35`):
    /// flips once per committed speculative step.
    pub gdn_ping_pong: u8,
    /// Rolling conv/QSA-tail ring cursor: slot of the next token's conv/tail
    /// state. Always `token_len % ring_capacity` after commit/rollback.
    pub ring_cursor: usize,
    /// Tokens drafted by the running speculative step but not committed yet
    /// (their page-table slots exist past `token_len`).
    pub drafted: usize,
    /// `token_len` value when the current draft started; `rollback_speculative`
    /// measures `accepted_len` from this base.
    pub draft_base: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PoolError {
    #[error("pool has no free page (capacity {capacity} pages exhausted)")]
   OutOfPages { capacity: usize },
    #[error("unknown sequence id {0}")]
    UnknownSeq(SeqId),
    #[error("page {0} is not referenced (refcount 0)")]
    NotReferenced(PageId),
    #[error("page {0} refcount underflow")]
    RefcountUnderflow(PageId),
    #[error("commit of {requested} tokens exceeds the {drafted} drafted tokens of seq {seq}")]
    OverCommit { seq: SeqId, requested: usize, drafted: usize },
    #[error("rollback to {accepted} exceeds the drafted region (base {base} + {drafted})")]
    RollbackBeyondDraft { seq: SeqId, accepted: usize, base: usize, drafted: usize },
}

/// Fixed-page KV pool with free-list allocation, refcounted CoW forks and
/// speculative commit/rollback.
///
/// Invariants:
/// - `page_refcounts[p] == 0` iff page `p` sits on the free list.
/// - A seq's page table never references a page with refcount 0.
/// - `ring_cursor == token_len % ring_capacity` after every commit/rollback.
#[derive(Clone, Debug)]
pub struct PagedKvPool {
    geometry: QsaKvGeometry,
    layout: PageLayout,
    ring_capacity: usize,
    n_pages: usize,
    page_refcounts: Vec<u32>,
    /// LIFO free list; `free_list[i]` is a page id with refcount 0.
    free_list: Vec<PageId>,
    seqs: Vec<Option<SeqKvState>>,
}

impl PagedKvPool {
    /// Build a pool of `n_pages` fixed pages for `dtype` on the Qwen4 geometry.
    ///
    /// `ring_capacity` is the conv/QSA-tail ring size in tokens; it must be a
    /// multiple of `block_size` so page boundaries and ring slots line up.
    pub fn new(geometry: QsaKvGeometry, dtype: KvDtype, n_pages: usize, ring_capacity: usize) -> Self {
        let block_size = geometry.block_size;
        assert!(block_size > 0, "block_size must be positive");
        assert!(
            ring_capacity % block_size == 0,
            "ring_capacity {ring_capacity} must be a multiple of block_size {block_size}"
        );
        let bytes_per_page = geometry.bytes_per_token() * block_size;
        let layout = PageLayout { dtype, block_size, bytes_per_page };
        let page_refcounts = vec![0_u32; n_pages];
        // Reverse so the first allocations hand out page 0, 1, 2, ... in order.
        let free_list: Vec<PageId> = (0..n_pages as PageId).rev().collect();
        Self {
            geometry,
            layout,
            ring_capacity,
            n_pages,
            page_refcounts,
            free_list,
            seqs: Vec::new(),
        }
    }

    pub const fn geometry(&self) -> &QsaKvGeometry {
        &self.geometry
    }

    pub const fn layout(&self) -> &PageLayout {
        &self.layout
    }

    /// Total physical pages in the pool.
    pub const fn n_pages(&self) -> usize {
        self.n_pages
    }

    /// Number of sequence slots created by [`Self::new_seq`] (including
    /// finished requests — the pool never retires seq ids).
    pub const fn n_seqs(&self) -> usize {
        self.seqs.len()
    }

    /// Pages currently referenced by at least one sequence.
    pub fn n_pages_in_use(&self) -> usize {
        self.page_refcounts.iter().filter(|&&r| r > 0).count()
    }

    /// Tokens one physical page holds.
    pub const fn block_size(&self) -> usize {
        self.layout.block_size
    }

    /// Refcount of one page (0 = free).
    pub fn page_refcount(&self, page: PageId) -> u32 {
        self.page_refcounts[page as usize]
    }

    /// Create an empty sequence. Returns its [`SeqId`].
    pub fn new_seq(&mut self) -> SeqId {
        let id = self.seqs.len() as SeqId;
        self.seqs.push(Some(SeqKvState {
            page_table: Vec::new(),
            token_len: 0,
            gdn_ping_pong: 0,
            ring_cursor: 0,
            drafted: 0,
            draft_base: 0,
        }));
        id
    }

    /// Borrow one sequence's state.
    pub fn seq(&self, seq: SeqId) -> Option<&SeqKvState> {
        self.seqs.get(seq as usize)?.as_ref()
    }

    fn state(&self, seq: SeqId) -> Result<&SeqKvState, PoolError> {
        self.seqs.get(seq as usize).and_then(|s| s.as_ref()).ok_or(PoolError::UnknownSeq(seq))
    }

    fn state_mut(&mut self, seq: SeqId) -> Result<&mut SeqKvState, PoolError> {
        self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or(PoolError::UnknownSeq(seq))
    }

    /// Free-list allocator: pop one page. Errors when the pool is exhausted.
    pub fn alloc_page(&mut self) -> Result<PageId, PoolError> {
        match self.free_list.pop() {
            Some(p) => {
                self.page_refcounts[p as usize] = 1;
                Ok(p)
            }
            None => Err(PoolError::OutOfPages { capacity: self.n_pages }),
        }
    }

    /// Free-list allocator: decrement a page's refcount; return it to the
    /// free list only when the refcount reaches 0 (CoW shared pages survive).
    pub fn free_page(&mut self, page: PageId) -> Result<(), PoolError> {
        let r = &mut self.page_refcounts[page as usize];
        if *r == 0 {
            return Err(PoolError::NotReferenced(page));
        }
        *r -= 1;
        if *r == 0 {
            self.free_list.push(page);
        }
        Ok(())
    }

    /// Allocate (or reuse) the page-table slot covering token `token_pos`.
    ///
    /// Copy-on-Write: when the slot exists but is shared (`refcount > 1`,
    /// i.e. a forked sibling still reads it), the slot is replaced by a fresh
    /// page and the old one's refcount drops — the writer never mutates a
    /// shared page in place. O(1) per touched page. The logical pool stores
    /// no KV bytes, so the CoW "copy" is the page-table divergence itself;
    /// the engine copies `bytes_per_page` at the same granularity.
    fn ensure_page(&mut self, seq: SeqId, token_pos: usize) -> Result<(), PoolError> {
        let bs = self.layout.block_size;
        let page_idx = token_pos / bs;
        let current = {
            let st = self.state(seq)?;
            st.page_table.get(page_idx).copied().unwrap_or(NO_PAGE)
        };
        if current != NO_PAGE && self.page_refcounts[current as usize] == 1 {
            return Ok(()); // exclusively owned, already backed
        }
        let fresh = self.alloc_page()?;
        if current != NO_PAGE {
            // CoW: detach from the shared page (it returns to the free list
            // only when the last sibling lets go).
            self.free_page(current)?;
        }
        let st = self.state_mut(seq)?;
        if st.page_table.len() <= page_idx {
            st.page_table.resize(page_idx + 1, NO_PAGE);
        }
        st.page_table[page_idx] = fresh;
        Ok(())
    }

    /// Draft `n_draft` speculative tokens for `seq` (allocate their pages).
    ///
    /// Fills the current partial page first, then allocates whole pages.
    /// Re-drafting the same step keeps the pages already drafted.
    pub fn propose_draft(&mut self, seq: SeqId, n_draft: usize) -> Result<(), PoolError> {
        let (start, drafted) = {
            let st = self.state(seq)?;
            (st.token_len, st.drafted)
        };
        let end = start + drafted + n_draft;
        for token_pos in start..end {
            self.ensure_page(seq, token_pos)?;
        }
        let st = self.state_mut(seq)?;
        st.drafted = drafted + n_draft;
        st.draft_base = start;
        Ok(())
    }

    /// Commit `n_accepted` drafted tokens of a speculative step.
    ///
    /// Advances `token_len`, flips the GDN ping-pong parity bit once per
    /// committed step (mirrors `ferrite_step_advance_v1`), and restores the
    /// rolling ring cursor to `token_len % ring_capacity`. Committed pages
    /// stay allocated; unaccepted drafted tokens stay drafted.
    pub fn commit_tokens(&mut self, seq: SeqId, n_accepted: usize) -> Result<(), PoolError> {
        {
            let st = self.state(seq)?;
            if n_accepted > st.drafted {
                return Err(PoolError::OverCommit {
                    seq,
                    requested: n_accepted,
                    drafted: st.drafted,
                });
            }
        }
        let ring_capacity = self.ring_capacity;
        let st = self.state_mut(seq)?;
        st.token_len += n_accepted;
        st.drafted -= n_accepted;
        st.gdn_ping_pong ^= 1;
        st.ring_cursor = st.token_len % ring_capacity;
        if st.drafted == 0 {
            st.draft_base = st.token_len;
        }
        Ok(())
    }

    /// End a speculative step: keep `accepted_len` drafted tokens, free the
    /// rejected tail pages past `accepted_len`, and restore the rolling ring
    /// cursor cleanly across `block_size` boundaries.
    ///
    /// `accepted_len` is measured from the draft base (`propose_draft`).
    /// A partially filled tail page is kept (its accepted tokens stay
    /// readable); pages fully past the last accepted token return to the
    /// free list unless a forked sibling still references them. Parity flips
    /// once when at least one token is accepted (the bonus-token contract of
    /// `ferrite_step_advance_v1`).
    pub fn rollback_speculative(&mut self, seq: SeqId, accepted_len: usize) -> Result<(), PoolError> {
        let (base, drafted, table_len) = {
            let st = self.state(seq)?;
            (st.draft_base, st.drafted, st.page_table.len())
        };
        if accepted_len > drafted {
            return Err(PoolError::RollbackBeyondDraft {
                seq,
                accepted: accepted_len,
                base,
                drafted,
            });
        }
        let kept_end = base + accepted_len; // first rejected token position
        let bs = self.layout.block_size;
        // Keep every page that holds the last accepted token (page-aligned or
        // partial); free whole pages strictly past it.
        let first_free_page = kept_end.div_ceil(bs);
        for page_idx in first_free_page..table_len {
            let st = self.state(seq)?;
            let page = st.page_table[page_idx];
            if page != NO_PAGE {
                self.free_page(page)?;
            }
        }
        let ring_capacity = self.ring_capacity;
        let st = self.state_mut(seq)?;
        st.page_table.truncate(first_free_page);
        st.token_len = kept_end;
        st.drafted = 0;
        st.draft_base = kept_end;
        if accepted_len > 0 {
            st.gdn_ping_pong ^= 1;
        }
        st.ring_cursor = st.token_len % ring_capacity;
        Ok(())
    }

    /// O(1)-per-page Copy-on-Write fork: `dst` starts as a full sibling of
    /// `src` sharing every page (refcounts bumped, zero KV bytes copied) and
    /// scalar state. The first divergent write CoW-detaches that page
    /// ([`Self::ensure_page`]); no page is ever mutated in place while shared.
    ///
    /// `dst_seq` must be a fresh (or already-empty) sequence; an existing
    /// sibling's pages are released first.
    pub fn fork_sequence(&mut self, src_seq: SeqId, dst_seq: SeqId) -> Result<(), PoolError> {
        let src = self.state(src_seq)?.clone();
        // Release a previous sibling's pages so overwriting dst cannot leak.
        let old_pages: Vec<PageId> = self
            .seqs
            .get(dst_seq as usize)
            .and_then(|s| s.as_ref())
            .map(|s| s.page_table.clone())
            .unwrap_or_default();
        for &page in &old_pages {
            if page != NO_PAGE {
                self.free_page(page)?;
            }
        }
        // Bump refcounts so the shared pages survive any later free.
        for &page in &src.page_table {
            if page != NO_PAGE {
                self.page_refcounts[page as usize] += 1;
            }
        }
        let dst_state = SeqKvState {
            page_table: src.page_table.clone(),
            token_len: src.token_len,
            gdn_ping_pong: src.gdn_ping_pong,
            ring_cursor: src.ring_cursor,
            drafted: src.drafted,
            draft_base: src.draft_base,
        };
        if self.seqs.len() <= dst_seq as usize {
            self.seqs.resize(dst_seq as usize + 1, None);
        }
        self.seqs[dst_seq as usize] = Some(dst_state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool_i8(n_pages: usize) -> PagedKvPool {
        PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8), KvDtype::I8, n_pages, 64)
    }

    fn pool_i4r(n_pages: usize) -> PagedKvPool {
        PagedKvPool::new(QsaKvGeometry::qwen4_35b_a3b(KvDtype::I4R), KvDtype::I4R, n_pages, 64)
    }

    #[test]
    fn page_layout_matches_geometry_math() {
        let pool = pool_i8(8);
        // i8: 10,960 B/tok * 4 tok = 43,840 B per page; i4r: 5,840 * 4 = 23,360 B.
        assert_eq!(pool.layout().bytes_per_page, 10_960 * 4);
        assert_eq!(pool.layout().block_size, 4);
        assert_eq!(pool.layout().dtype, KvDtype::I8);
        let pool4 = pool_i4r(8);
        assert_eq!(pool4.layout().bytes_per_page, 5_840 * 4);
        assert_eq!(pool4.layout().dtype, KvDtype::I4R);
    }

    #[test]
    fn free_list_alloc_and_free_roundtrip() {
        let mut pool = pool_i8(3);
        let a = pool.alloc_page().unwrap();
        let b = pool.alloc_page().unwrap();
        assert_ne!(a, b);
        assert_eq!(pool.page_refcount(a), 1);
        assert_eq!(pool.n_pages_in_use(), 2);
        pool.free_page(a).unwrap();
        assert_eq!(pool.page_refcount(a), 0);
        assert_eq!(pool.n_pages_in_use(), 1);
        // Freed page returns to the free list: re-alloc succeeds.
        let c = pool.alloc_page().unwrap();
        assert_eq!(c, a, "LIFO free list must hand the freed page back");
        assert_eq!(pool.page_refcount(c), 1);
        // Exhaustion errors instead of panicking.
        let _d = pool.alloc_page().unwrap();
        assert_eq!(
            pool.alloc_page(),
            Err(PoolError::OutOfPages { capacity: 3 }),
            "3-page pool exhausted after 3 allocs"
        );
        // Double free is rejected.
        pool.free_page(c).unwrap();
        assert_eq!(pool.free_page(c), Err(PoolError::NotReferenced(c)));
    }

    #[test]
    fn commit_advances_tokens_flips_parity_and_ring_cursor() {
        let mut pool = pool_i8(16);
        let seq = pool.new_seq();
        pool.propose_draft(seq, 8).unwrap();
        assert_eq!(pool.seq(seq).unwrap().token_len, 0);
        assert_eq!(pool.seq(seq).unwrap().drafted, 8);
        pool.commit_tokens(seq, 8).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 8);
        assert_eq!(st.drafted, 0);
        assert_eq!(st.gdn_ping_pong, 1, "one committed step flips parity once");
        assert_eq!(st.ring_cursor, 8 % 64);
        // Over-commit past the drafted region is an error, not a silent grow.
        assert_eq!(
            pool.commit_tokens(seq, 1),
            Err(PoolError::OverCommit { seq, requested: 1, drafted: 0 })
        );
        // Unknown sequences error instead of panicking.
        assert_eq!(pool.commit_tokens(7, 1), Err(PoolError::UnknownSeq(7)));
    }

    #[test]
    fn rollback_across_pos_31_to_32_boundary_frees_only_rejected_pages() {
        // 31 committed tokens = pages 0..6 full (28 tokens) + page 7 partial
        // (tokens 28..30). Token 31 fills page 7; token 32 opens page 8.
        let mut pool = pool_i8(16);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 31);
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 31);
        assert_eq!(st.page_table.len(), 8, "31 tokens need 8 page slots");
        assert_eq!(st.ring_cursor, 31 % 64);
        let parity_after_commit = st.gdn_ping_pong;

        // Draft 4 tokens (31..34): fills page 7's last slot (31) and opens
        // page 8 (32..34).
        pool.propose_draft(seq, 4).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.page_table.len(), 9, "draft crosses the pos=31->32 boundary");

        // Roll back to accepted_len = 1: token 31 accepted (page 7 stays,
        // still partial), tokens 32..34 rejected (page 8 freed).
        pool.rollback_speculative(seq, 1).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 32, "31 committed + 1 accepted = 32");
        assert_eq!(st.page_table.len(), 8, "page 8 freed, page 7 kept (partial)");
        assert_eq!(pool.page_refcount(st.page_table[7]), 1);
        assert_eq!(st.ring_cursor, 32 % 64, "ring cursor restored cleanly at a boundary");
        assert_eq!(st.gdn_ping_pong, parity_after_commit ^ 1, "accepted_len > 0 flips parity once");

        // Roll back to 0 with a fresh draft that opens whole new pages.
        pool.propose_draft(seq, 8).unwrap(); // tokens 32..39 -> pages 8, 9
        pool.rollback_speculative(seq, 0).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 32);
        assert_eq!(st.page_table.len(), 8, "both new pages freed");
        assert_eq!(st.gdn_ping_pong, parity_after_commit ^ 1, "accepted_len == 0 does not flip parity");
        // The two freed pages are back on the free list.
        assert_eq!(pool.n_pages_in_use(), 8, "only the 8 committed pages stay referenced");
    }

    #[test]
    fn rollback_frees_partial_and_whole_pages_by_refcount() {
        let mut pool = pool_i8(16);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 4); // exactly one page
        pool.propose_draft(seq, 5).unwrap(); // tokens 4..8 -> page 1 (4..7) + page 2 (8)
        assert_eq!(pool.seq(seq).unwrap().page_table.len(), 3);
        // Accept 4 of 5: kept_end = 8 is page-aligned, pages 1 and 2 both go.
        pool.rollback_speculative(seq, 4).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 8);
        assert_eq!(st.page_table.len(), 2, "pages 1 and 2 both freed (kept_end page-aligned)");
        assert_eq!(pool.n_pages_in_use(), 2);
    }

    #[test]
    fn fork_shares_pages_with_refcounts_and_cow_detaches_on_write() {
        let mut pool = pool_i8(16);
        let src = pool.new_seq();
        pool.commit_tokens_full_for_test(src, 6); // pages 0, 1 (page 1 partial: tokens 4, 5)
        let dst = pool.new_seq();
        pool.fork_sequence(src, dst).unwrap();

        // Fork is O(1) per page: tables and scalar state identical, refcounts 2.
        let s = pool.seq(src).unwrap();
        let d = pool.seq(dst).unwrap();
        assert_eq!(s.page_table, d.page_table);
        assert_eq!(s.token_len, d.token_len);
        assert_eq!(s.ring_cursor, d.ring_cursor);
        assert_eq!(s.gdn_ping_pong, d.gdn_ping_pong);
        for &page in &s.page_table {
            assert_eq!(pool.page_refcount(page), 2, "forked pages are shared");
        }
        assert_eq!(pool.n_pages_in_use(), 2, "the fork allocates no extra pages");

        // CoW: src drafts token 6 into the shared partial page 1 -> the slot
        // detaches to a fresh page; dst keeps reading the original page.
        let shared_page = pool.seq(src).unwrap().page_table[1];
        pool.propose_draft(src, 1).unwrap();
        let detached = pool.seq(src).unwrap().page_table[1];
        assert_ne!(detached, shared_page, "writing a shared page must CoW-detach");
        assert_eq!(pool.page_refcount(shared_page), 1, "dst keeps the original page");
        assert_eq!(pool.page_refcount(detached), 1, "src owns the fresh page");
        assert_eq!(pool.seq(dst).unwrap().page_table[1], shared_page, "dst table untouched");
        assert_eq!(pool.seq(dst).unwrap().token_len, 6, "dst state untouched");
        // Committing the drafted token does not re-allocate; the detached
        // page simply becomes committed.
        pool.commit_tokens(src, 1).unwrap();
        assert_eq!(pool.seq(src).unwrap().page_table[1], detached);
        assert_eq!(pool.seq(src).unwrap().token_len, 7);
    }

    #[test]
    fn fork_refcount_survives_sibling_rollback() {
        let mut pool = pool_i8(16);
        let src = pool.new_seq();
        pool.commit_tokens_full_for_test(src, 8); // pages 0, 1
        let dst = pool.new_seq();
        pool.fork_sequence(src, dst).unwrap();
        // dst drafts and rolls back its own fresh page; the shared pages
        // (refcount 2) must survive.
        pool.propose_draft(dst, 4).unwrap(); // tokens 8..11 -> fresh page 2
        pool.rollback_speculative(dst, 0).unwrap();
        assert_eq!(pool.n_pages_in_use(), 2, "dst's rejected page freed, shared pages kept");
        assert_eq!(pool.page_refcount(pool.seq(src).unwrap().page_table[0]), 2);
        // Same cycle on src: refcounts drop to 1, pages stay referenced.
        pool.propose_draft(src, 4).unwrap();
        pool.rollback_speculative(src, 0).unwrap();
        assert_eq!(pool.n_pages_in_use(), 2);
        assert_eq!(pool.page_refcount(0), 2, "still shared by dst");
    }

    #[test]
    fn unknown_seq_errors_are_returned_not_panics() {
        let mut pool = pool_i8(4);
        assert_eq!(pool.seq(9), None);
        assert_eq!(pool.fork_sequence(9, 0), Err(PoolError::UnknownSeq(9)));
        assert_eq!(pool.propose_draft(3, 1), Err(PoolError::UnknownSeq(3)));
        assert_eq!(pool.rollback_speculative(3, 0), Err(PoolError::UnknownSeq(3)));
        let seq = pool.new_seq();
        assert_eq!(pool.rollback_speculative(seq, 1), Err(PoolError::RollbackBeyondDraft {
            seq,
            accepted: 1,
            base: 0,
            drafted: 0,
        }));
    }

    /// Test helper: commit `n` tokens through the real draft/commit path
    /// (the public API drafts first; this keeps tests honest about ordering).
    impl PagedKvPool {
        fn commit_tokens_full_for_test(&mut self, seq: SeqId, n: usize) {
            let mut done = 0;
            while done < n {
                let chunk = (n - done).min(64);
                self.propose_draft(seq, chunk).unwrap();
                self.commit_tokens(seq, chunk).unwrap();
                done += chunk;
            }
        }
    }
}