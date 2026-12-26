//! Paged KV pool: fixed `block_size`-token pages (`i8` / `i4r`), a free-list
//! and evictable VRAM prefix cache LRU allocator with `Vec<u32>` page refcounts
//! and monotonic per-page generation counters, per-sequence [`SeqKvState`]
//! (page table, token length, GDN ping-pong parity bit, rolling conv/QSA-tail
//! ring cursor), speculative commit/rollback, zero-copy VRAM prefix
//! resurrection, and CoW-aware write allocation / [`PagedKvPool::fork_sequence`].
//!
//! Physical page geometry is the paged kernel's consumer contract:
//! `k_pages_i8 [n_pages, 2, 4, 256]` (`kernels/hip/gfx1201/ferrite_attn_qsa_decode.hip:12`).
//! The pool owns page bookkeeping only — no GPU, no HTTP (ADR 0001).

use std::collections::VecDeque;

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
    /// If this sequence adopted a cached prefix whose `token_len` was not
    /// block-aligned (`token_len % block_size != 0`), its last adopted physical
    /// page may still be referenced by longer cached prefix checkpoints sitting
    /// in `cached_lru` with refcount 0. `ensure_writable_range` MUST CoW-detach
    /// this page on first write (retaining the original page in `cached_lru`
    /// with its `page_gen` intact) even when its active refcount is 1.
    pub adopted_partial_page: Option<PageId>,
}

impl SeqKvState {
    fn empty() -> Self {
        Self {
            page_table: Vec::new(),
            token_len: 0,
            gdn_ping_pong: 0,
            ring_cursor: 0,
            drafted: 0,
            draft_base: 0,
            adopted_partial_page: None,
        }
    }
}

/// Shared partial page that was Copy-on-Write detached during
/// [`PagedKvPool::ensure_writable_range`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CowDetach {
    pub logical_page: usize,
    pub old_page: PageId,
    pub new_page: PageId,
}

/// Device-side updates produced by [`PagedKvPool::ensure_writable_range`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WriteAllocOutcome {
    /// Newly mapped or CoW-detached `(logical_page, new_phys_page)` entries
    /// that must be updated in the device page table.
    pub table_updates: Vec<(usize, PageId)>,
    /// Shared partial pages that were CoW-detached; the GPU backend must copy
    /// `old_page -> new_page` across all QSA layers before writing new tokens into the tail.
    pub cow_copies: Vec<CowDetach>,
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

/// Fixed-page KV pool with free-list allocation, evictable VRAM prefix cache
/// LRU, monotonic per-page generation counters, refcounted CoW forks/writes,
/// and speculative commit/rollback.
///
/// Invariants:
/// - Every physical page `p` is in exactly one of three states:
///   1. **In-use**: `page_refcounts[p] > 0` and `!in_cached_lru[p]`.
///   2. **Free-immediate**: `page_refcounts[p] == 0`, `!in_cached_lru[p]`,
///      and `p` sits once on `free_list` (preferred first by `alloc_page`).
///   3. **Cached-evictable**: `page_refcounts[p] == 0`, `in_cached_lru[p]`,
///      and `p` has a live entry in `cached_lru` (evicted FIFO/LRU only when
///      `free_list` is empty).
/// - `n_in_use + free_list.len() + cached_count == n_pages`.
/// - A seq's page table never references a page with refcount 0.
/// - `ring_cursor == token_len % ring_capacity` after every commit/rollback.
#[derive(Clone, Debug)]
pub struct PagedKvPool {
    geometry: QsaKvGeometry,
    layout: PageLayout,
    ring_capacity: usize,
    n_pages: usize,
    page_refcounts: Vec<u32>,
    /// Monotonic generation bumped every time `alloc_page` hands out page `p`.
    page_gen: Vec<u64>,
    /// Number of physical pages with `page_refcounts[p] > 0`.
    n_in_use: usize,
    /// LIFO free list; `free_list[i]` is a page id with refcount 0 and `!in_cached_lru`.
    free_list: Vec<PageId>,
    /// FIFO/LRU queue of `(page_id, stamp)` entries for evictable VRAM prefix pages.
    /// Entries whose stamp does not match `lru_stamp[p]` are stale and skipped lazily.
    cached_lru: VecDeque<(PageId, u64)>,
    /// Exact membership flag for evictable VRAM cache pages (`refcount == 0`).
    in_cached_lru: Vec<bool>,
    /// Latest valid `cached_lru` stamp for each page (`0` when not cached).
    lru_stamp: Vec<u64>,
    /// Monotonic clock assigning unique stamps for `cached_lru` pushes/touches.
    lru_clock: u64,
    /// Exact count of pages with `in_cached_lru[p] == true`.
    cached_count: usize,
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
        let page_gen = vec![0_u64; n_pages];
        let in_cached_lru = vec![false; n_pages];
        let lru_stamp = vec![0_u64; n_pages];
        // Reverse so the first allocations hand out page 0, 1, 2, ... in order.
        let free_list: Vec<PageId> = (0..n_pages as PageId).rev().collect();
        Self {
            geometry,
            layout,
            ring_capacity,
            n_pages,
            page_refcounts,
            page_gen,
            n_in_use: 0,
            free_list,
            cached_lru: VecDeque::new(),
            in_cached_lru,
            lru_stamp,
            lru_clock: 0,
            cached_count: 0,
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

    /// Number of sequence slots created by [`Self::new_seq`] or
    /// [`Self::ensure_seq_slot`].
    pub const fn n_seqs(&self) -> usize {
        self.seqs.len()
    }

    /// Pages currently referenced by at least one sequence.
    pub fn n_pages_in_use(&self) -> usize {
        self.n_in_use
    }

    /// Unreferenced pages immediately available on the free list (not holding cached prefixes).
    pub fn n_pages_free_immediate(&self) -> usize {
        self.free_list.len()
    }

    /// Unreferenced pages currently retained in the evictable VRAM prefix cache LRU.
    pub fn n_pages_cached(&self) -> usize {
        self.cached_count
    }

    /// Total pages available for allocation (`free_list` + evictable `cached_lru`).
    pub fn n_pages_available(&self) -> usize {
        self.n_pages - self.n_in_use
    }

    /// Tokens one physical page holds.
    pub const fn block_size(&self) -> usize {
        self.layout.block_size
    }

    /// Refcount of one page (0 = free or cached-evictable).
    pub fn page_refcount(&self, page: PageId) -> u32 {
        self.page_refcounts[page as usize]
    }

    /// Monotonic allocation generation counter of one physical page.
    pub fn page_gen(&self, page: PageId) -> u64 {
        self.page_gen[page as usize]
    }

    /// Create an empty sequence. Returns its [`SeqId`].
    pub fn new_seq(&mut self) -> SeqId {
        let id = self.seqs.len() as SeqId;
        self.seqs.push(Some(SeqKvState::empty()));
        id
    }

    /// Ensure fixed sequence slot `seq` exists; if currently `None` (or beyond
    /// `seqs.len()`), initialize it to an empty [`SeqKvState`].
    pub fn ensure_seq_slot(&mut self, seq: SeqId) {
        let idx = seq as usize;
        if self.seqs.len() <= idx {
            self.seqs.resize(idx + 1, None);
        }
        if self.seqs[idx].is_none() {
            self.seqs[idx] = Some(SeqKvState::empty());
        }
    }

    /// Borrow one sequence's state.
    pub fn seq(&self, seq: SeqId) -> Option<&SeqKvState> {
        self.seqs.get(seq as usize)?.as_ref()
    }

    /// Borrow one sequence's logical-to-physical page table.
    pub fn page_table(&self, seq: SeqId) -> Result<&[PageId], PoolError> {
        Ok(&self.state(seq)?.page_table)
    }

    /// Return the first `n_pages` `(page_id, page_gen)` pairs of `seq` for
    /// recording a zero-copy VRAM prefix snapshot.
    pub fn snapshot_page_gens(
        &self,
        seq: SeqId,
        n_pages: usize,
    ) -> Result<Vec<(PageId, u64)>, PoolError> {
        let st = self.state(seq)?;
        let count = n_pages.min(st.page_table.len());
        let mut out = Vec::with_capacity(count);
        for &page in &st.page_table[..count] {
            let generation = if page != NO_PAGE { self.page_gen[page as usize] } else { 0 };
            out.push((page, generation));
        }
        Ok(out)
    }

    /// Decrement refcounts for all pages in `seq` and remove `seq` (sets slot to `None`).
    ///
    /// When `retain_in_cache` is `true`, any page whose refcount drops to `0` is
    /// moved to the back of `cached_lru` with its `page_gen` preserved so a later
    /// sequence sharing the prefix can resurrect it zero-copy via
    /// [`Self::adopt_prefix_pages`]. When `false`, pages dropping to `0` go
    /// straight to `free_list`.
    ///
    /// Returns the `(PageId, page_gen)` pairs that belonged to `seq`.
    pub fn free_seq(
        &mut self,
        seq: SeqId,
        retain_in_cache: bool,
    ) -> Result<Vec<(PageId, u64)>, PoolError> {
        let st = self
            .seqs
            .get_mut(seq as usize)
            .and_then(Option::take)
            .ok_or(PoolError::UnknownSeq(seq))?;
        let mut pages = Vec::with_capacity(st.page_table.len());
        for &page in &st.page_table {
            if page != NO_PAGE {
                pages.push((page, self.page_gen[page as usize]));
                self.release_page(page, retain_in_cache)?;
            }
        }
        Ok(pages)
    }

    /// Free any existing pages on `seq` (if present) and reset `seq` to a fresh
    /// empty [`SeqKvState`].
    pub fn reset_seq(
        &mut self,
        seq: SeqId,
        retain_in_cache: bool,
    ) -> Result<Vec<(PageId, u64)>, PoolError> {
        let idx = seq as usize;
        if self.seqs.len() <= idx {
            self.seqs.resize(idx + 1, None);
        }
        let mut pages = Vec::new();
        if let Some(old) = self.seqs[idx].take() {
            pages.reserve(old.page_table.len());
            for &page in &old.page_table {
                if page != NO_PAGE {
                    pages.push((page, self.page_gen[page as usize]));
                    self.release_page(page, retain_in_cache)?;
                }
            }
        }
        self.seqs[idx] = Some(SeqKvState::empty());
        Ok(pages)
    }

    fn state(&self, seq: SeqId) -> Result<&SeqKvState, PoolError> {
        self.seqs.get(seq as usize).and_then(|s| s.as_ref()).ok_or(PoolError::UnknownSeq(seq))
    }

    fn state_mut(&mut self, seq: SeqId) -> Result<&mut SeqKvState, PoolError> {
        self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or(PoolError::UnknownSeq(seq))
    }

    fn push_cached_lru(&mut self, page: PageId) {
        let idx = page as usize;
        debug_assert_eq!(self.page_refcounts[idx], 0);
        debug_assert!(!self.in_cached_lru[idx]);
        self.lru_clock += 1;
        let stamp = self.lru_clock;
        self.in_cached_lru[idx] = true;
        self.lru_stamp[idx] = stamp;
        self.cached_count += 1;
        self.cached_lru.push_back((page, stamp));
        self.maybe_compact_cached_lru();
    }

    fn maybe_compact_cached_lru(&mut self) {
        let threshold = self.cached_count.saturating_mul(2).saturating_add(64);
        if self.cached_lru.len() > threshold {
            let in_cached = &self.in_cached_lru;
            let refcounts = &self.page_refcounts;
            let stamps = &self.lru_stamp;
            self.cached_lru.retain(|&(p, stamp)| {
                let idx = p as usize;
                in_cached[idx] && refcounts[idx] == 0 && stamps[idx] == stamp
            });
        }
    }

    fn release_page(&mut self, page: PageId, retain_in_cache: bool) -> Result<(), PoolError> {
        let idx = page as usize;
        let r = &mut self.page_refcounts[idx];
        if *r == 0 {
            return Err(PoolError::NotReferenced(page));
        }
        *r -= 1;
        if *r == 0 {
            self.n_in_use -= 1;
            if retain_in_cache {
                self.push_cached_lru(page);
            } else {
                self.free_list.push(page);
            }
        }
        Ok(())
    }

    /// Allocate one physical page: pops from `free_list` first, then evicts the
    /// oldest page from `cached_lru` FIFO/LRU if `free_list` is empty. Increments
    /// `page_gen[p]` on every allocation. Errors only when every physical page is
    /// actively referenced.
    pub fn alloc_page(&mut self) -> Result<PageId, PoolError> {
        if let Some(p) = self.free_list.pop() {
            let idx = p as usize;
            debug_assert_eq!(self.page_refcounts[idx], 0);
            debug_assert!(!self.in_cached_lru[idx]);
            self.in_cached_lru[idx] = false;
            self.page_gen[idx] += 1;
            self.page_refcounts[idx] = 1;
            self.n_in_use += 1;
            return Ok(p);
        }

        while let Some((p, stamp)) = self.cached_lru.pop_front() {
            let idx = p as usize;
            if !self.in_cached_lru[idx]
                || self.page_refcounts[idx] > 0
                || self.lru_stamp[idx] != stamp
            {
                continue;
            }
            self.in_cached_lru[idx] = false;
            self.lru_stamp[idx] = 0;
            self.cached_count -= 1;
            self.page_gen[idx] += 1;
            self.page_refcounts[idx] = 1;
            self.n_in_use += 1;
            return Ok(p);
        }

        Err(PoolError::OutOfPages { capacity: self.n_pages })
    }

    /// Free-list allocator: decrement a page's refcount; return it to the
    /// free list only when the refcount reaches 0 (CoW shared pages survive).
    pub fn free_page(&mut self, page: PageId) -> Result<(), PoolError> {
        self.release_page(page, false)
    }

    /// Returns `true` iff every `(page, gen)` still holds its exact generation
    /// in VRAM (either actively referenced or retained in `cached_lru` without
    /// having been evicted or overwritten by any subsequent `alloc_page`).
    pub fn are_cached_pages_valid(&self, pages: &[(PageId, u64)]) -> bool {
        pages.iter().all(|&(p, g)| {
            let idx = p as usize;
            idx < self.n_pages
                && self.page_gen[idx] == g
                && (self.page_refcounts[idx] > 0 || self.in_cached_lru[idx])
        })
    }

    /// Atomically attach an existing VRAM prefix (`pages`) to `dst_seq` zero-copy.
    ///
    /// If any page in `pages` was evicted or reused (`!are_cached_pages_valid`),
    /// returns `Ok(false)` without mutating anything so the caller can fall back
    /// to Host-RAM restore. Otherwise resets `dst_seq` (releasing any old pages
    /// of `dst_seq` to `free_list`), attaches every page in `pages` (resurrecting
    /// any `refcount == 0` pages from `cached_lru` and bumping refcounts), sets
    /// `token_len`, `drafted = 0`, `draft_base = token_len`, and
    /// `ring_cursor = token_len % ring_capacity`, and returns `Ok(true)`.
    pub fn adopt_prefix_pages(
        &mut self,
        dst_seq: SeqId,
        pages: &[(PageId, u64)],
        token_len: usize,
    ) -> Result<bool, PoolError> {
        if !self.are_cached_pages_valid(pages) {
            return Ok(false);
        }

        // Acquire references before releasing dst_seq's old pages so any overlap
        // between old and adopted pages never drops transiently to refcount 0.
        let mut new_table = Vec::with_capacity(pages.len());
        for &(p, _) in pages {
            let idx = p as usize;
            if self.page_refcounts[idx] == 0 {
                debug_assert!(self.in_cached_lru[idx]);
                self.in_cached_lru[idx] = false;
                self.lru_stamp[idx] = 0;
                self.cached_count -= 1;
                self.n_in_use += 1;
            }
            self.page_refcounts[idx] += 1;
            new_table.push(p);
        }

        let dst_idx = dst_seq as usize;
        if self.seqs.len() <= dst_idx {
            self.seqs.resize(dst_idx + 1, None);
        }
        if let Some(old) = self.seqs[dst_idx].take() {
            for &page in &old.page_table {
                if page != NO_PAGE {
                    self.release_page(page, false)?;
                }
            }
        }

        let adopted_partial_page = if token_len % self.layout.block_size != 0 {
            new_table.last().copied().filter(|&p| p != NO_PAGE)
        } else {
            None
        };
        self.seqs[dst_idx] = Some(SeqKvState {
            page_table: new_table,
            token_len,
            gdn_ping_pong: 0,
            ring_cursor: token_len % self.ring_capacity,
            drafted: 0,
            draft_base: token_len,
            adopted_partial_page,
        });
        Ok(true)
    }

    /// Refresh LRU recency of any valid unreferenced pages in `pages` that
    /// currently reside in `cached_lru`.
    pub fn touch_cached_pages(&mut self, pages: &[(PageId, u64)]) {
        for &(p, g) in pages {
            let idx = p as usize;
            if idx < self.n_pages
                && self.page_gen[idx] == g
                && self.in_cached_lru[idx]
                && self.page_refcounts[idx] == 0
            {
                self.lru_clock += 1;
                let stamp = self.lru_clock;
                self.lru_stamp[idx] = stamp;
                self.cached_lru.push_back((p, stamp));
            }
        }
        self.maybe_compact_cached_lru();
    }

    /// LRU stamp of the cached page that `alloc_page` would evict when servicing
    /// an allocation of `alloc_pages` pages, plus a `margin` safety buffer.
    ///
    /// Returns `None` when `free_list` alone covers the allocation (zero cached
    /// pages will be evicted) or when `cached_lru` holds no valid entries.
    /// Otherwise walks `cached_lru` from the front (oldest first), skipping stale
    /// entries (`!in_cached_lru[p]` or `lru_stamp[p] != stamp`), counts valid
    /// cached entries until `need_evict = alloc_pages - free_list.len() + margin`
    /// is reached (or the queue ends), and returns the last counted stamp. Any
    /// cached page with `lru_stamp[p] <= cutoff` sits inside the imminent
    /// eviction window.
    pub fn eviction_cutoff_stamp(&self, alloc_pages: usize, margin: usize) -> Option<u64> {
        if alloc_pages <= self.free_list.len() {
            return None;
        }
        let need_evict = alloc_pages
            .saturating_sub(self.free_list.len())
            .saturating_add(margin);
        let mut counted = 0usize;
        let mut last_stamp: Option<u64> = None;
        for &(p, stamp) in &self.cached_lru {
            let idx = p as usize;
            if !self.in_cached_lru[idx] || self.lru_stamp[idx] != stamp {
                continue;
            }
            counted += 1;
            last_stamp = Some(stamp);
            if counted >= need_evict {
                break;
            }
        }
        last_stamp
    }

    /// Returns `true` if any `(page, gen)` in `pages` is currently a valid cached
    /// page (`page_gen` matches and `in_cached_lru`) whose LRU stamp is at or
    /// below `cutoff_stamp` — i.e. genuinely inside the imminent eviction window.
    pub fn any_page_at_or_below_stamp(&self, pages: &[(PageId, u64)], cutoff_stamp: u64) -> bool {
        pages.iter().any(|&(p, expected_gen)| {
            let idx = p as usize;
            idx < self.n_pages
                && self.page_gen[idx] == expected_gen
                && self.in_cached_lru[idx]
                && self.lru_stamp[idx] <= cutoff_stamp
        })
    }

    /// Ensure every logical page covering `start_pos .. start_pos + count` is
    /// mapped and exclusively owned (`refcount == 1`) by `seq`.
    ///
    /// - Missing slots (`NO_PAGE` or beyond `page_table.len()`) allocate a fresh page.
    /// - Shared slots (`refcount > 1`) CoW-detach into a fresh page; when the
    ///   write starts mid-page (`pg * block_size < start_pos`), the detachment
    ///   is recorded in [`WriteAllocOutcome::cow_copies`] so the GPU backend
    ///   copies the preserved prefix slots `0 .. start_pos % block_size` before
    ///   writing the new tail tokens.
    /// - Atomic on [`PoolError::OutOfPages`]: if the pool lacks enough available
    ///   pages for the entire range, returns `Err` without mutating any state.
    pub fn ensure_writable_range(
        &mut self,
        seq: SeqId,
        start_pos: usize,
        count: usize,
    ) -> Result<WriteAllocOutcome, PoolError> {
        let _ = self.state(seq)?;
        if count == 0 {
            return Ok(WriteAllocOutcome::default());
        }

        let bs = self.layout.block_size;
        let first_page = start_pos / bs;
        let last_page_excl = (start_pos + count).div_ceil(bs);

        let adopted_partial = self.state(seq)?.adopted_partial_page;
        let mut needed = 0usize;
        {
            let st = self.state(seq)?;
            for pg in first_page..last_page_excl {
                let current = st.page_table.get(pg).copied().unwrap_or(NO_PAGE);
                let needs_cow = current != NO_PAGE
                    && (self.page_refcounts[current as usize] > 1 || adopted_partial == Some(current));
                if current == NO_PAGE || needs_cow {
                    needed += 1;
                }
            }
        }
        if needed > self.n_pages_available() {
            return Err(PoolError::OutOfPages { capacity: self.n_pages });
        }

        {
            let st = self.state_mut(seq)?;
            if st.page_table.len() < last_page_excl {
                st.page_table.resize(last_page_excl, NO_PAGE);
            }
        }

        let mut outcome = WriteAllocOutcome::default();
        for pg in first_page..last_page_excl {
            let current = self.state(seq)?.page_table[pg];
            let is_adopted_partial = current != NO_PAGE && adopted_partial == Some(current);
            if current != NO_PAGE && self.page_refcounts[current as usize] == 1 && !is_adopted_partial {
                continue;
            }
            let fresh = self.alloc_page()?;
            if current != NO_PAGE {
                // Retain an adopted partial tail page in `cached_lru` (with its
                // original `page_gen` intact) so longer cached prefix checkpoints
                // sharing that page are never silently mutated or invalidated.
                self.release_page(current, is_adopted_partial)?;
                if pg * bs < start_pos {
                    outcome.cow_copies.push(CowDetach {
                        logical_page: pg,
                        old_page: current,
                        new_page: fresh,
                    });
                }
                if is_adopted_partial {
                    self.state_mut(seq)?.adopted_partial_page = None;
                }
            }
            self.state_mut(seq)?.page_table[pg] = fresh;
            outcome.table_updates.push((pg, fresh));
        }

        Ok(outcome)
    }

    /// Set `seq`'s committed token length directly, clearing any pending draft
    /// bookkeeping, syncing `ring_cursor = new_token_len % ring_capacity`, and
    /// freeing any trailing pages past `new_token_len.div_ceil(block_size)`.
    pub fn set_committed_len(
        &mut self,
        seq: SeqId,
        new_token_len: usize,
        retain_freed_in_cache: bool,
    ) -> Result<(), PoolError> {
        let bs = self.layout.block_size;
        let keep_pages = new_token_len.div_ceil(bs);
        let ring_capacity = self.ring_capacity;
        let trailing = {
            let st = self.state_mut(seq)?;
            let tail = if st.page_table.len() > keep_pages {
                st.page_table.split_off(keep_pages)
            } else {
                Vec::new()
            };
            st.token_len = new_token_len;
            st.drafted = 0;
            st.draft_base = new_token_len;
            st.ring_cursor = new_token_len % ring_capacity;
            tail
        };
        for page in trailing {
            if page != NO_PAGE {
                self.release_page(page, retain_freed_in_cache)?;
            }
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
        // Bump refcounts first so shared pages (even if src_seq == dst_seq)
        // never drop transiently to refcount 0 while releasing old dst pages.
        for &page in &src.page_table {
            if page != NO_PAGE {
                self.page_refcounts[page as usize] += 1;
            }
        }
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
        let dst_state = SeqKvState {
            page_table: src.page_table.clone(),
            token_len: src.token_len,
            gdn_ping_pong: src.gdn_ping_pong,
            ring_cursor: src.ring_cursor,
            drafted: src.drafted,
            draft_base: src.draft_base,
            adopted_partial_page: src.adopted_partial_page,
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

    fn assert_pool_invariants(pool: &PagedKvPool) {
        let counted_in_use = pool.page_refcounts.iter().filter(|&&r| r > 0).count();
        let counted_cached = pool.in_cached_lru.iter().filter(|&&c| c).count();
        assert_eq!(pool.n_pages_in_use(), counted_in_use, "n_in_use must match refcounts");
        assert_eq!(pool.n_pages_cached(), counted_cached, "cached_count must match flags");
        assert_eq!(
            pool.n_pages_in_use() + pool.n_pages_free_immediate() + pool.n_pages_cached(),
            pool.n_pages(),
            "in_use + free_immediate + cached must partition n_pages"
        );
        assert_eq!(
            pool.n_pages_available(),
            pool.n_pages_free_immediate() + pool.n_pages_cached(),
            "n_pages_available must equal free_immediate + cached"
        );
        let mut seen_free = vec![false; pool.n_pages()];
        for &p in &pool.free_list {
            let idx = p as usize;
            assert!(!seen_free[idx], "duplicate page {p} in free_list");
            seen_free[idx] = true;
            assert_eq!(pool.page_refcounts[idx], 0, "free_list page {p} must have refcount 0");
            assert!(!pool.in_cached_lru[idx], "free_list page {p} must not be in cached_lru");
        }
        for p in 0..pool.n_pages() {
            if pool.page_refcounts[p] > 0 {
                assert!(!pool.in_cached_lru[p], "in-use page {p} must not be in cached_lru");
                assert!(!seen_free[p], "in-use page {p} must not be in free_list");
            }
        }
    }

    #[test]
    fn retain_in_cache_drains_free_list_first_then_evicts_lru_fifo_and_bumps_gen() {
        let mut pool = pool_i8(4);
        assert_pool_invariants(&pool);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 8); // pages 0, 1
        assert_eq!(pool.page_table(seq).unwrap(), &[0, 1]);
        assert_eq!(pool.page_gen(0), 1);
        assert_eq!(pool.page_gen(1), 1);
        assert_eq!(pool.n_pages_in_use(), 2);
        assert_eq!(pool.n_pages_free_immediate(), 2);
        assert_eq!(pool.n_pages_cached(), 0);
        assert_eq!(pool.n_pages_available(), 2);

        let retained = pool.free_seq(seq, true).unwrap();
        assert_eq!(retained, vec![(0, 1), (1, 1)]);
        assert_eq!(pool.seq(seq), None);
        assert_eq!(pool.n_pages_in_use(), 0);
        assert_eq!(pool.n_pages_free_immediate(), 2);
        assert_eq!(pool.n_pages_cached(), 2);
        assert_eq!(pool.n_pages_available(), 4);
        assert!(pool.are_cached_pages_valid(&retained));
        assert_pool_invariants(&pool);

        // alloc_page() must drain free_list (pages 2, 3) BEFORE touching cached_lru.
        let p2 = pool.alloc_page().unwrap();
        let p3 = pool.alloc_page().unwrap();
        assert_eq!((p2, p3), (2, 3));
        assert_eq!(pool.page_gen(2), 1);
        assert_eq!(pool.page_gen(3), 1);
        assert_eq!(pool.n_pages_free_immediate(), 0);
        assert_eq!(pool.n_pages_cached(), 2);
        assert!(pool.are_cached_pages_valid(&retained));
        assert_pool_invariants(&pool);

        // Next alloc_page() must evict the oldest cached page (0) FIFO and bump page_gen.
        let ev0 = pool.alloc_page().unwrap();
        assert_eq!(ev0, 0);
        assert_eq!(pool.page_gen(0), 2);
        assert_eq!(pool.n_pages_cached(), 1);
        assert!(!pool.are_cached_pages_valid(&retained), "evicting page 0 invalidates prefix");
        assert!(pool.are_cached_pages_valid(&[(1, 1)]), "page 1 is still cached");
        assert_pool_invariants(&pool);

        // Next alloc_page() evicts page 1 and exhausts the pool.
        let ev1 = pool.alloc_page().unwrap();
        assert_eq!(ev1, 1);
        assert_eq!(pool.page_gen(1), 2);
        assert_eq!(pool.n_pages_cached(), 0);
        assert_eq!(pool.n_pages_available(), 0);
        assert!(!pool.are_cached_pages_valid(&[(1, 1)]));
        assert_eq!(pool.alloc_page(), Err(PoolError::OutOfPages { capacity: 4 }));
        assert_pool_invariants(&pool);
    }

    #[test]
    fn adopt_prefix_pages_resurrects_from_cache_and_is_atomic_on_eviction() {
        let mut pool = pool_i8(4);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);

        // Seq 0 populates 8 tokens (pages 0, 1) and snapshots them.
        pool.commit_tokens_full_for_test(0, 8);
        let snap = pool.snapshot_page_gens(0, 2).unwrap();
        assert_eq!(snap, vec![(0, 1), (1, 1)]);

        // Seq 1 holds its own page (page 2).
        pool.commit_tokens_full_for_test(1, 4);
        assert_eq!(pool.page_table(1).unwrap(), &[2]);

        // Free seq 0 into VRAM cache.
        pool.free_seq(0, true).unwrap();
        assert_eq!(pool.n_pages_cached(), 2);
        assert_eq!(pool.n_pages_free_immediate(), 1); // page 3
        assert_pool_invariants(&pool);

        // Seq 1 adopts seq 0's cached prefix zero-copy: pages 0, 1 resurrected,
        // old page 2 released to free_list.
        assert!(pool.adopt_prefix_pages(1, &snap, 8).unwrap());
        let st1 = pool.seq(1).unwrap();
        assert_eq!(st1.page_table, vec![0, 1]);
        assert_eq!(st1.token_len, 8);
        assert_eq!(st1.drafted, 0);
        assert_eq!(st1.draft_base, 8);
        assert_eq!(st1.ring_cursor, 8);
        assert_eq!(pool.n_pages_cached(), 0, "resurrected pages removed from cached_count");
        assert_eq!(pool.n_pages_in_use(), 2);
        assert_eq!(pool.n_pages_free_immediate(), 2);
        assert_eq!(pool.page_refcount(0), 1);
        assert_eq!(pool.page_refcount(1), 1);
        assert_eq!(pool.page_refcount(2), 0);
        assert_pool_invariants(&pool);

        // Adopting the exact pages seq 1 already owns must not corrupt free_list or refcounts.
        assert!(pool.adopt_prefix_pages(1, &snap, 8).unwrap());
        assert_eq!(pool.page_refcount(0), 1);
        assert_eq!(pool.page_refcount(1), 1);
        assert_pool_invariants(&pool);

        // Free seq 1 to cache, then drain free_list (2 pages) + evict 1 cached page (page 0).
        pool.free_seq(1, true).unwrap();
        assert_eq!(pool.n_pages_cached(), 2);
        pool.ensure_seq_slot(2);
        pool.commit_tokens_full_for_test(2, 12); // consumes 2 free pages + evicts page 0
        assert_eq!(pool.n_pages_cached(), 1, "only page 1 remains cached");
        let seq2_before = pool.seq(2).unwrap().clone();
        assert_pool_invariants(&pool);

        // Atomic failure: page 0 was evicted so adopt_prefix_pages returns Ok(false)
        // and mutates neither seq 2 nor page 1's cached state.
        assert!(!pool.adopt_prefix_pages(2, &snap, 8).unwrap());
        assert_eq!(pool.seq(2).unwrap(), &seq2_before);
        assert_eq!(pool.n_pages_cached(), 1);
        assert_eq!(pool.page_refcount(1), 0);
        assert_pool_invariants(&pool);

        // Freeing a sequence with retain_in_cache = false must not leave pages adoptable.
        let non_cached = pool.free_seq(2, false).unwrap();
        assert!(!pool.are_cached_pages_valid(&non_cached));
        assert!(!pool.adopt_prefix_pages(0, &non_cached, 12).unwrap());
        assert_eq!(pool.seq(0), None, "failed adopt must not create or mutate dst_seq");
        assert_pool_invariants(&pool);
    }

    #[test]
    fn touch_and_resurrect_preserve_exact_lru_order_and_bound_queue() {
        let mut pool = pool_i8(3);
        let s0 = pool.new_seq();
        let s1 = pool.new_seq();
        let s2 = pool.new_seq();
        pool.commit_tokens_full_for_test(s0, 4); // page 0
        pool.commit_tokens_full_for_test(s1, 4); // page 1
        pool.commit_tokens_full_for_test(s2, 4); // page 2
        let p0 = pool.free_seq(s0, true).unwrap(); // cached order: [0]
        let p1 = pool.free_seq(s1, true).unwrap(); // cached order: [0, 1]
        let _p2 = pool.free_seq(s2, true).unwrap(); // cached order: [0, 1, 2]
        assert_eq!(pool.n_pages_cached(), 3);

        // Touch page 0 many times: moves 0 to MRU and exercises lazy compaction.
        for _ in 0..150 {
            pool.touch_cached_pages(&p0);
        }
        assert_eq!(pool.n_pages_cached(), 3);
        assert!(pool.cached_lru.len() <= 70, "stale entries must be compacted");
        assert_pool_invariants(&pool);

        // Resurrect page 1 then re-cache it: cached order becomes [2, 0, 1].
        assert!(pool.adopt_prefix_pages(s1, &p1, 4).unwrap());
        assert_eq!(pool.n_pages_cached(), 2);
        pool.free_seq(s1, true).unwrap();
        assert_eq!(pool.n_pages_cached(), 3);
        assert_pool_invariants(&pool);

        // Eviction must strictly follow true LRU order: 2, then 0, then 1.
        assert_eq!(pool.alloc_page().unwrap(), 2);
        assert_eq!(pool.alloc_page().unwrap(), 0);
        assert_eq!(pool.alloc_page().unwrap(), 1);
        assert_eq!(pool.n_pages_cached(), 0);
        assert_pool_invariants(&pool);
    }

    #[test]
    fn ensure_writable_range_cow_detaches_partial_shared_pages_and_is_atomic_on_oom() {
        let mut pool = pool_i8(5);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);
        pool.ensure_seq_slot(2);

        // Seq 0 writes 6 tokens (pages 0, 1; page 1 partial with 2 tokens).
        let out0 = pool.ensure_writable_range(0, 0, 6).unwrap();
        assert_eq!(out0.table_updates, vec![(0, 0), (1, 1)]);
        assert!(out0.cow_copies.is_empty());
        pool.set_committed_len(0, 6, false).unwrap();

        // Seq 1 shares seq 0's 6-token prefix zero-copy.
        let snap0 = pool.snapshot_page_gens(0, 2).unwrap();
        assert!(pool.adopt_prefix_pages(1, &snap0, 6).unwrap());
        assert_eq!(pool.page_refcount(0), 2);
        assert_eq!(pool.page_refcount(1), 2);
        assert_pool_invariants(&pool);

        // Partial shared write on seq 1 starting at pos 6 (6 % 4 == 2 != 0) across
        // logical page 1 (shared partial -> CoW copy required) and logical page 2 (fresh).
        let out1 = pool.ensure_writable_range(1, 6, 4).unwrap();
        assert_eq!(out1.table_updates, vec![(1, 2), (2, 3)]);
        assert_eq!(
            out1.cow_copies,
            vec![CowDetach { logical_page: 1, old_page: 1, new_page: 2 }]
        );
        assert_eq!(pool.page_refcount(1), 1, "seq 0 retains original page 1");
        assert_eq!(pool.page_refcount(2), 1, "seq 1 exclusively owns detached page 2");
        assert_eq!(pool.page_refcount(3), 1, "seq 1 exclusively owns fresh page 3");
        assert_pool_invariants(&pool);

        // Re-writing unshared partial range on seq 1 is a no-op (no allocs, no CoW).
        let out1_again = pool.ensure_writable_range(1, 7, 2).unwrap();
        assert_eq!(out1_again, WriteAllocOutcome::default());

        // Page-aligned write on a shared page detaches WITHOUT cow_copies.
        let snap_p0 = pool.snapshot_page_gens(0, 1).unwrap();
        assert!(pool.adopt_prefix_pages(2, &snap_p0, 4).unwrap());
        assert_eq!(pool.page_refcount(0), 3);
        let out2 = pool.ensure_writable_range(2, 0, 4).unwrap();
        assert_eq!(out2.table_updates, vec![(0, 4)]);
        assert!(
            out2.cow_copies.is_empty(),
            "page-aligned CoW detach needs no prefix copy"
        );
        assert_eq!(pool.page_refcount(0), 2);
        assert_eq!(pool.n_pages_available(), 0);
        assert_pool_invariants(&pool);

        // Atomic OOM: free seq 2 so exactly 1 page is available, then ask seq 1
        // for a write requiring 2 allocations (CoW on shared page 0? No, pages 3 & 4).
        pool.free_seq(2, false).unwrap();
        assert_eq!(pool.n_pages_available(), 1);
        let seq1_before = pool.seq(1).unwrap().clone();
        assert_eq!(
            pool.ensure_writable_range(1, 10, 10), // covers logical pages 2 (owned), 3 (missing), 4 (missing) -> needs 2
            Err(PoolError::OutOfPages { capacity: 5 })
        );
        assert_eq!(pool.seq(1).unwrap(), &seq1_before, "OOM must leave seq state untouched");
        assert_eq!(pool.n_pages_available(), 1, "OOM must leak zero pages");

        // Also verify OOM atomicity when the failing range begins with a shared CoW page.
        assert_eq!(
            pool.ensure_writable_range(0, 2, 10), // logical page 0 (shared -> 1), page 1 (owned -> 0), page 2 (missing -> 1) -> needs 2
            Err(PoolError::OutOfPages { capacity: 5 })
        );
        assert_eq!(pool.page_refcount(0), 2, "OOM must not detach shared page 0");
        assert_eq!(pool.n_pages_available(), 1);
        assert_pool_invariants(&pool);
    }

    #[test]
    fn set_committed_len_trims_trailing_pages_to_free_or_cache() {
        let mut pool = pool_i8(8);
        let seq = pool.new_seq();
        pool.ensure_writable_range(seq, 0, 16).unwrap(); // 4 pages
        pool.set_committed_len(seq, 16, false).unwrap();
        assert_eq!(pool.page_table(seq).unwrap().len(), 4);
        assert_eq!(pool.seq(seq).unwrap().ring_cursor, 16);

        // Trim from 16 -> 10 tokens (keep 3 pages, release page 3 to free_list).
        pool.set_committed_len(seq, 10, false).unwrap();
        let st = pool.seq(seq).unwrap();
        assert_eq!(st.token_len, 10);
        assert_eq!(st.drafted, 0);
        assert_eq!(st.draft_base, 10);
        assert_eq!(st.ring_cursor, 10);
        assert_eq!(st.page_table.len(), 3);
        assert_eq!(pool.n_pages_in_use(), 3);
        assert_eq!(pool.n_pages_cached(), 0);
        assert_eq!(pool.n_pages_free_immediate(), 5);
        assert_pool_invariants(&pool);

        // Trim from 10 -> 4 tokens (keep 1 page, retain pages 1 & 2 in cache).
        let snap3 = pool.snapshot_page_gens(seq, 3).unwrap();
        pool.set_committed_len(seq, 4, true).unwrap();
        assert_eq!(pool.page_table(seq).unwrap().len(), 1);
        assert_eq!(pool.n_pages_in_use(), 1);
        assert_eq!(pool.n_pages_cached(), 2);
        assert!(pool.are_cached_pages_valid(&snap3));
        assert_pool_invariants(&pool);
    }

    #[test]
    fn four_concurrent_sequences_shared_prefix_diverge_speculate_and_reuse_slots() {
        let mut pool = pool_i8(20);
        for slot in 0..4 {
            pool.ensure_seq_slot(slot);
        }

        // Slot 0 prefills a 10-token shared prefix (pages 0, 1 full; page 2 partial: 2 tokens).
        pool.ensure_writable_range(0, 0, 10).unwrap();
        pool.set_committed_len(0, 10, false).unwrap();
        let prefix = pool.snapshot_page_gens(0, 3).unwrap();
        assert_eq!(pool.n_pages_in_use(), 3);

        // Slots 1, 2, 3 adopt the exact same 10-token prefix zero-copy.
        for slot in 1..4 {
            assert!(pool.adopt_prefix_pages(slot, &prefix, 10).unwrap());
        }
        assert_eq!(pool.n_pages_in_use(), 3, "4 concurrent slots share 3 physical pages");
        for &(p, _) in &prefix {
            assert_eq!(pool.page_refcount(p), 4);
        }
        assert_pool_invariants(&pool);

        // Slot 0 writes tokens 10..16 (CoW-detaches partial page 2 + allocates page 3),
        // then commits 14 tokens (page 3 stays partial).
        let out0 = pool.ensure_writable_range(0, 10, 6).unwrap();
        assert_eq!(out0.cow_copies.len(), 1);
        assert_eq!(out0.cow_copies[0].logical_page, 2);
        assert_eq!(out0.cow_copies[0].old_page, prefix[2].0);
        pool.set_committed_len(0, 14, false).unwrap();

        // Slot 1 writes tokens 10..20 (CoW-detaches partial page 2 + allocates pages 3, 4),
        // then accepts only 2 new tokens -> trims back to 12 tokens (frees logical pages 3 & 4).
        let out1 = pool.ensure_writable_range(1, 10, 10).unwrap();
        assert_eq!(out1.cow_copies.len(), 1);
        pool.set_committed_len(1, 12, false).unwrap();
        assert_eq!(pool.page_table(1).unwrap().len(), 3);

        // Slot 2 uses classic propose_draft + rollback_speculative on the shared partial page.
        pool.propose_draft(2, 6).unwrap(); // tokens 10..15 -> CoW-detaches page 2 + new page 3
        pool.rollback_speculative(2, 2).unwrap(); // keeps 12 tokens, frees rejected page 3
        assert_eq!(pool.seq(2).unwrap().token_len, 12);
        assert_eq!(pool.page_table(2).unwrap().len(), 3);
        assert_pool_invariants(&pool);

        // Slot 3 still holds the original shared partial page (now refcount 1).
        // Free slot 3 with retain_in_cache = true: shared pages 0, 1 drop to refcount 3,
        // while original page 2 drops to 0 and enters cached_lru!
        assert_eq!(pool.page_refcount(prefix[2].0), 1);
        pool.free_seq(3, true).unwrap();
        assert_eq!(pool.n_pages_cached(), 1);
        assert!(pool.are_cached_pages_valid(&prefix));
        assert_pool_invariants(&pool);

        // Reuse slot 3 via reset_seq and resurrect the full 10-token prefix zero-copy
        // (pages 0, 1 active + page 2 resurrected from cached_lru).
        pool.reset_seq(3, false).unwrap();
        assert!(pool.adopt_prefix_pages(3, &prefix, 10).unwrap());
        assert_eq!(pool.n_pages_cached(), 0);
        assert_eq!(pool.page_refcount(prefix[0].0), 4);
        assert_eq!(pool.page_refcount(prefix[2].0), 1);
        assert_pool_invariants(&pool);

        // Finish all 4 slots cleanly (slots 0, 1, 2 cached; slot 3 uncached after reset).
        pool.free_seq(0, true).unwrap();
        pool.free_seq(1, true).unwrap();
        pool.free_seq(2, true).unwrap();
        pool.free_seq(3, false).unwrap();
        assert_eq!(pool.n_pages_in_use(), 0, "zero leaked pages after full 4-slot lifecycle");
        assert_pool_invariants(&pool);
    }

    #[test]
    fn adopt_prefix_pages_upgrades_overlapping_prefix_without_dropping_gens_or_leaking() {
        let mut pool = pool_i8(10);
        pool.ensure_seq_slot(0);
        pool.ensure_seq_slot(1);
        pool.ensure_seq_slot(2);

        // Seq 0 prefills prefix A (10 tokens -> pages 0, 1 full; page 2 partial with 2 tokens).
        pool.ensure_writable_range(0, 0, 10).unwrap();
        pool.set_committed_len(0, 10, false).unwrap();
        let snap_a = pool.snapshot_page_gens(0, 3).unwrap();
        assert_eq!(snap_a, vec![(0, 1), (1, 1), (2, 1)]);

        // Seq 1 adopts prefix A.
        assert!(pool.adopt_prefix_pages(1, &snap_a, 10).unwrap());
        assert_eq!(pool.page_refcount(0), 2);
        assert_eq!(pool.page_refcount(1), 2);
        assert_eq!(pool.page_refcount(2), 2);

        // Seq 0 extends A -> A+B (16 tokens): CoW-detaches shared partial page 2 into page 3
        // and allocates page 4, leaving pages 0 & 1 shared with seq 1.
        let out0 = pool.ensure_writable_range(0, 10, 6).unwrap();
        assert_eq!(out0.cow_copies.len(), 1);
        assert_eq!(out0.cow_copies[0].old_page, 2);
        pool.set_committed_len(0, 16, false).unwrap();
        let snap_ab = pool.snapshot_page_gens(0, 4).unwrap();
        assert_eq!(snap_ab[0], (0, 1));
        assert_eq!(snap_ab[1], (1, 1));
        let p_b0 = snap_ab[2].0;
        let p_b1 = snap_ab[3].0;

        // Seq 2 also adopts A (so pages 0, 1 have refcount 3; old page 2 has refcount 2),
        // then seq 0 frees into cached_lru so B's tail pages (p_b0, p_b1) become cached
        // while A's pages (0, 1) remain actively referenced.
        assert!(pool.adopt_prefix_pages(2, &snap_a, 10).unwrap());
        pool.free_seq(0, true).unwrap();
        assert_eq!(pool.page_refcount(0), 2);
        assert_eq!(pool.page_refcount(1), 2);
        assert_eq!(pool.page_refcount(2), 2);
        assert_eq!(pool.page_refcount(p_b0), 0);
        assert_eq!(pool.page_refcount(p_b1), 0);
        assert_eq!(pool.n_pages_cached(), 2);

        // Drop seq 2 so seq 1 is the SOLE holder of page 0, 1, 2 right before upgrade.
        pool.free_seq(2, false).unwrap();
        assert_eq!(pool.page_refcount(0), 1);
        assert_eq!(pool.page_refcount(1), 1);
        assert_eq!(pool.page_refcount(2), 1);

        // Upgrade seq 1 from A (10 tokens, [0, 1, 2]) to A+B (16 tokens, [0, 1, p_b0, p_b1]).
        // Shared pages 0 & 1 must stay at refcount 1 with unchanged page_gen == 1,
        // old unshared page 2 must be freed, and p_b0/p_b1 resurrected from cache.
        assert!(pool.adopt_prefix_pages(1, &snap_ab, 16).unwrap());
        assert_eq!(pool.page_table(1).unwrap(), &[0, 1, p_b0, p_b1]);
        assert_eq!(pool.seq(1).unwrap().token_len, 16);
        assert_eq!(pool.page_refcount(0), 1);
        assert_eq!(pool.page_refcount(1), 1);
        assert_eq!(pool.page_refcount(2), 0);
        assert_eq!(pool.page_refcount(p_b0), 1);
        assert_eq!(pool.page_refcount(p_b1), 1);
        assert_eq!(pool.page_gen(0), 1);
        assert_eq!(pool.page_gen(1), 1);
        assert_eq!(pool.page_gen(p_b0), 1);
        assert_eq!(pool.page_gen(p_b1), 1);
        assert_eq!(pool.n_pages_cached(), 0);
        assert_eq!(pool.n_pages_in_use(), 4);
        assert_pool_invariants(&pool);

        pool.free_seq(1, false).unwrap();
        assert_eq!(pool.n_pages_in_use(), 0, "zero leaked pages after upgrade");
        assert_pool_invariants(&pool);
    }

    #[test]
    fn eviction_cutoff_none_when_free_list_covers_alloc() {
        let mut pool = pool_i8(4);
        // Fresh pool: free_list == n_pages, any reasonable alloc returns None.
        assert_eq!(pool.eviction_cutoff_stamp(4, 1024), None);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 4); // page 0
        assert_eq!(pool.eviction_cutoff_stamp(3, 0), None, "3 <= 3 free pages");
        pool.free_seq(seq, true).unwrap();
        // free_list has 3 pages again (0, 2, 3): 3-page alloc evicts nothing.
        assert_eq!(pool.eviction_cutoff_stamp(3, 0), None);
        // 4 > 3 free: must evict 1 cached page (margin 0) -> oldest stamp.
        let cutoff = pool.eviction_cutoff_stamp(4, 0).expect("one eviction imminent");
        assert!(pool.any_page_at_or_below_stamp(&[(0, 1)], cutoff));
    }

    #[test]
    fn eviction_cutoff_with_drained_free_list_skips_stale_entries() {
        let mut pool = pool_i8(4);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 8); // pages 0, 1
        let retained = pool.snapshot_page_gens(seq, 2).unwrap();
        pool.free_seq(seq, true).unwrap(); // cached: [0, 1]; free_list: [2, 3]
        assert_eq!(pool.n_pages_free_immediate(), 2);
        let _p2 = pool.alloc_page().unwrap();
        let _p3 = pool.alloc_page().unwrap();
        assert_eq!(pool.n_pages_free_immediate(), 0, "free_list drained");
        assert_eq!(pool.n_pages_cached(), 2);

        // Touch page 0: pushes a fresh MRU entry and leaves a stale front entry.
        pool.touch_cached_pages(&retained[..1]);
        assert!(pool.cached_lru.len() >= 3, "stale entry remains in queue");

        // need_evict = 1 - 0 + 0 = 1: the walk must skip the stale front entry
        // and return the stamp of the next valid entry (page 1).
        let cutoff = pool.eviction_cutoff_stamp(1, 0).expect("eviction window exists");
        assert!(
            pool.any_page_at_or_below_stamp(&[(1, 1)], cutoff),
            "page 1 (valid front) sits inside the cutoff window"
        );
        // Page 0 was just touched to MRU: its fresh stamp is above the cutoff.
        assert!(
            !pool.any_page_at_or_below_stamp(&[(0, 1)], cutoff),
            "touched page 0 must be above the front cutoff"
        );

        // A wide margin covers both pages: cutoff >= page 0's fresh stamp.
        let wide = pool.eviction_cutoff_stamp(2, 0).expect("two evictions");
        assert!(pool.any_page_at_or_below_stamp(&[(0, 1)], wide));
        assert!(pool.any_page_at_or_below_stamp(&[(1, 1)], wide));
        assert_pool_invariants(&pool);
    }

    #[test]
    fn eviction_cutoff_none_when_no_valid_cached_entries() {
        let pool = pool_i8(4);
        // free_list empty AND cached_lru empty -> nothing to evict, no cutoff.
        let mut drained = pool_i8(2);
        let seq = drained.new_seq();
        drained.commit_tokens_full_for_test(seq, 8); // both pages in use
        assert_eq!(drained.eviction_cutoff_stamp(1, 0), None, "no cached entries");
        assert_eq!(pool.eviction_cutoff_stamp(0, 0), None);
    }

    #[test]
    fn any_page_at_or_below_stamp_rejects_invalidated_gens() {
        let mut pool = pool_i8(4);
        let seq = pool.new_seq();
        pool.commit_tokens_full_for_test(seq, 8); // pages 0, 1 (gen 1)
        let _retained = pool.snapshot_page_gens(seq, 2).unwrap();
        pool.free_seq(seq, true).unwrap();
        let _p2 = pool.alloc_page().unwrap();
        let _p3 = pool.alloc_page().unwrap();
        // Evict page 0 (gen bumps to 2): its retained (0, 1) pair is dead.
        let ev0 = pool.alloc_page().unwrap();
        assert_eq!(ev0, 0);
        let cutoff = pool
            .eviction_cutoff_stamp(1, 0)
            .expect("page 1 still cached");
        assert!(
            !pool.any_page_at_or_below_stamp(&[(0, 1)], cutoff),
            "stale gen (0, 1) must not count even below the cutoff"
        );
        assert!(pool.any_page_at_or_below_stamp(&[(1, 1)], cutoff));
        // Out-of-range page id is rejected, not a panic.
        assert!(!pool.any_page_at_or_below_stamp(&[(99, 1)], cutoff));
        // Mixed list: one live cached page is enough for true.
        assert!(pool.any_page_at_or_below_stamp(&[(0, 1), (1, 1)], cutoff));
        assert_pool_invariants(&pool);
    }

    #[test]
    fn adopted_unaligned_partial_tail_page_cows_even_at_refcount_one() {
        // block_size = 4. Seq A fills 7 tokens (page 0: [0..4), page 1: [4..7)).
        // Both a mid-checkpoint at 5 tokens (pages [0, 1]) and the full 7-token
        // checkpoint (pages [0, 1]) snapshot page 1 with the same `page_gen`.
        let mut pool = pool_i8(8);
        let seq_a = pool.new_seq();
        pool.ensure_writable_range(seq_a, 0, 7).unwrap();
        pool.set_committed_len(seq_a, 7, false).unwrap();
        let full_ckpt = pool.snapshot_page_gens(seq_a, 2).unwrap();
        let mid_ckpt = pool.snapshot_page_gens(seq_a, 2).unwrap(); // 5.div_ceil(4) == 2
        let orig_tail_page = full_ckpt[1].0;
        let orig_tail_gen = full_ckpt[1].1;
        pool.free_seq(seq_a, true).unwrap();

        // Seq B adopts the unaligned 5-token checkpoint (refcount of orig_tail_page becomes 1).
        let seq_b = pool.new_seq();
        assert!(pool.adopt_prefix_pages(seq_b, &mid_ckpt, 5).unwrap());
        assert_eq!(pool.seq(seq_b).unwrap().adopted_partial_page, Some(orig_tail_page));

        // Writing new tokens starting at pos 5 MUST CoW-detach `orig_tail_page` even
        // though its active refcount is 1, emit a `CowDetach`, and retain `orig_tail_page`
        // untouched in `cached_lru` so `full_ckpt` stays valid!
        let alloc = pool.ensure_writable_range(seq_b, 5, 3).unwrap();
        assert_eq!(alloc.cow_copies.len(), 1);
        assert_eq!(alloc.cow_copies[0].logical_page, 1);
        assert_eq!(alloc.cow_copies[0].old_page, orig_tail_page);
        assert_ne!(alloc.cow_copies[0].new_page, orig_tail_page);
        assert_eq!(pool.seq(seq_b).unwrap().adopted_partial_page, None);
        assert_eq!(pool.page_table(seq_b).unwrap()[1], alloc.cow_copies[0].new_page);
        assert!(
            pool.are_cached_pages_valid(&full_ckpt),
            "full checkpoint tail page must remain valid and untouched in cached_lru"
        );
        assert_eq!(pool.page_gen[orig_tail_page as usize], orig_tail_gen);

        // Subsequent writes to Seq B's own newly detached page must NOT CoW again.
        let alloc2 = pool.ensure_writable_range(seq_b, 6, 2).unwrap();
        assert!(alloc2.cow_copies.is_empty());
        assert!(alloc2.table_updates.is_empty());
        assert_pool_invariants(&pool);
    }
}