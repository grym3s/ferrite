//! Host-RAM / mmap reader for the PLE N-gram table (`blk.1.ple_ngram.weight`).
//!
//! The live table is 160M rows x 128 E4M3 bytes (19.07 GiB) under one fixed BF16 scalar and
//! stays in host RAM / a read-only mmap (`MappingTier::CpuMmapOnly`): it never consumes R9700
//! VRAM. Only the Layer-2 injection vector this produces (<= 320 KB) crosses H2D, overlapped
//! behind Layer 0. The `PlePrefetchQueue` consumes DFlash2 drafter tokens early so the
//! Layer-1 PLE gather has its rows hot in cache and never stalls GPU submission.

use std::fs::File;

use memmap2::Mmap;

use crate::relayout::{decode_bf16_to_f32, decode_e4m3_to_f32};

/// Row width of the PLE N-gram table (128 E4M3 bytes per row).
pub const PLE_ROW_WIDTH: usize = 128;
/// Number of n-gram heads summed into one injection vector.
pub const PLE_NUM_HEADS: usize = 16;
/// Bound on queued DFlash2 prefetch hints; overflow drops the oldest hint (advisory only).
pub const PLE_PREFETCH_DEPTH: usize = 4096;

/// Backing store: either a live read-only mmap of the container data or an owned buffer (tests).
enum Store {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

/// Zero-VRAM reader over an E4M3 PLE N-gram plane: `n_rows` rows of [`PLE_ROW_WIDTH`] bytes,
/// all values under one fixed BF16 scalar decoded at gather time.
pub struct PleNgramTable {
    store: Store,
    n_rows: u64,
    scale_bf16: u16,
}

impl PleNgramTable {
    /// Wrap `n_rows * 128` E4M3 bytes already resident in memory (unit tests, small tables).
    pub fn from_owned(data: Vec<u8>, n_rows: u64, scale_bf16: u16) -> Self {
        assert_eq!(data.len() as u64, n_rows * PLE_ROW_WIDTH as u64);
        Self { store: Store::Owned(data), n_rows, scale_bf16 }
    }

    /// Read-only mmap of `bytes` of `path` starting at `offset` (the `.rad` data plane).
    /// The caller pins `n_rows = bytes / 128`; the file is never mutated.
    pub fn open_mmap(path: impl AsRef<std::path::Path>, offset: u64, bytes: u64, scale_bf16: u16) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // Safety: opened read-only; the model file is never mutated by this process (AGENTS.md).
        let mmap = unsafe { Mmap::map(&file)? };
        let start = offset as usize;
        let end = start + bytes as usize;
        if end > mmap.len() {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "ple plane out of file"));
        }
        // Advise the kernel to stream the mapping sequentially; non-blocking, advisory.
        let _ = mmap.advise(memmap2::Advice::Sequential);
        Ok(Self { store: Store::Mmap(mmap), n_rows: bytes / PLE_ROW_WIDTH as u64, scale_bf16 })
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    pub fn scale_bf16(&self) -> u16 {
        self.scale_bf16
    }

    #[inline]
    fn row(&self, r: u64) -> &[u8] {
        let start = (r as usize) * PLE_ROW_WIDTH;
        let data: &[u8] = match &self.store {
            Store::Mmap(m) => m,
            Store::Owned(v) => v,
        };
        &data[start..start + PLE_ROW_WIDTH]
    }

    /// Gather the 16 hashed rows for a token window and accumulate them (scaled) into `out_128`.
    pub fn gather_token_window_f32(&self, token_window: &[u32; 4], out_128: &mut [f32; PLE_ROW_WIDTH]) {
        let mut rows = [0u64; PLE_NUM_HEADS];
        hash_ngram_rows(token_window, self.n_rows, &mut rows);
        self.gather_token_ple_f32(&rows, out_128);
    }

    /// Accumulate 16 E4M3 rows into `out_128` under the table's fixed BF16 scalar:
    /// `out[c] = bf16_scalar * sum_h e4m3(rows[h][c])`.
    pub fn gather_token_ple_f32(&self, rows: &[u64; PLE_NUM_HEADS], out_128: &mut [f32; PLE_ROW_WIDTH]) {
        let scale = decode_bf16_to_f32(self.scale_bf16);
        for (c, o) in out_128.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for &r in rows {
                acc += decode_e4m3_to_f32(self.row(r)[c]);
            }
            *o = acc * scale;
        }
    }

    /// Touch one byte of a row so callers can verify a prefetch pulled it into process memory.
    pub fn touch_row(&self, row: u64) -> u8 {
        self.row(row % self.n_rows)[0]
    }
}

/// Splitmix64 finalizer: deterministic, no external RNG state.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic 16-head n-gram row hashing: head `h` folds the 4-token window with a
/// head-specific seed and reduces into `0..n_rows`. `out_rows.len()` must be [`PLE_NUM_HEADS`].
pub fn hash_ngram_rows(token_window: &[u32; 4], n_rows: u64, out_rows: &mut [u64; PLE_NUM_HEADS]) {
    assert!(n_rows > 0);
    for (h, slot) in out_rows.iter_mut().enumerate() {
        let mut x = mix64(0x9E37_79B9_85EB_F1A2 ^ (h as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        for &tok in token_window {
            x = mix64(x ^ (mix64(u64::from(tok)).wrapping_add(0xA076_1D64_78BD_642F)));
        }
        *slot = x % n_rows;
    }
}

/// Bounded, non-blocking queue of DFlash2 drafter tokens awaiting PLE row prefetch.
/// Hints are advisory: a full queue drops the oldest hint, and prefetch never blocks.
pub struct PlePrefetchQueue {
    ring: Box<[u32; PLE_PREFETCH_DEPTH]>,
    head: usize,
    len: usize,
    window: [u32; 4],
}

impl Default for PlePrefetchQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl PlePrefetchQueue {
    pub fn new() -> Self {
        Self { ring: Box::new([0u32; PLE_PREFETCH_DEPTH]), head: 0, len: 0, window: [0; 4] }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Enqueue drafter draft tokens as readahead hints (oldest dropped on overflow).
    pub fn hint_tokens(&mut self, draft_tokens: &[u32]) {
        for &t in draft_tokens {
            if self.len == PLE_PREFETCH_DEPTH {
                self.head = (self.head + 1) % PLE_PREFETCH_DEPTH; // drop oldest
                self.len -= 1;
            }
            let tail = (self.head + self.len) % PLE_PREFETCH_DEPTH;
            self.ring[tail] = t;
            self.len += 1;
        }
    }

    /// Pop the next hinted token and issue a non-blocking readahead of its PLE row.
    /// Returns `None` when the queue is empty (never blocks).
    pub fn prefetch_next(&mut self, table: &PleNgramTable) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let tok = self.ring[self.head];
        self.head = (self.head + 1) % PLE_PREFETCH_DEPTH;
        self.len -= 1;
        // Slide the token into the rolling 4-token window and touch the 16 rows the Layer-1
        // gather will read for it (same hash as gather_token_window_f32). Plain loads fault
        // each row's page in ahead of the verify step; rows are 128 B, sub-page.
        self.window = [self.window[1], self.window[2], self.window[3], tok];
        let mut rows = [0u64; PLE_NUM_HEADS];
        hash_ngram_rows(&self.window, table.n_rows(), &mut rows);
        for r in rows {
            std::hint::black_box(table.touch_row(r));
        }
        Some(tok)
    }

    /// Drain every queued hint (used at prefill boundaries).
    pub fn drain(&mut self, table: &PleNgramTable) {
        while self.prefetch_next(table).is_some() {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_table() -> PleNgramTable {
        // 32 rows x 128 E4M3 bytes; row r byte c = pattern keyed to (r, c).
        let n_rows = 32u64;
        let data: Vec<u8> = (0..n_rows as usize)
            .flat_map(|r| (0..PLE_ROW_WIDTH).map(move |c| ((r * 7 + c * 3) % 128) as u8))
            .collect();
        PleNgramTable::from_owned(data, n_rows, 0x3F80) // bf16 1.0
    }

    #[test]
    fn hash_is_deterministic_and_in_range() {
        let mut a = [0u64; PLE_NUM_HEADS];
        let mut b = [0u64; PLE_NUM_HEADS];
        let w = [101u32, 202, 303, 404];
        hash_ngram_rows(&w, 160_000_000, &mut a);
        hash_ngram_rows(&w, 160_000_000, &mut b);
        assert_eq!(a, b, "same window must hash identically");
        assert!(a.iter().all(|&r| r < 160_000_000));
        let w2 = [101u32, 202, 303, 405];
        let mut c = [0u64; PLE_NUM_HEADS];
        hash_ngram_rows(&w2, 160_000_000, &mut c);
        assert_ne!(a, c, "one token change must move the heads");
        // Head indices differ for the same window.
        assert!(a.windows(2).any(|p| p[0] != p[1]));
    }

    #[test]
    fn gather_exact_e4m3_math() {
        // 2-row table: row 0 all 0x38 (1.0), row 1 all 0x40 (2.0); scalar bf16 2.0 (0x4000).
        let mut data = vec![0x38u8; PLE_ROW_WIDTH];
        data.extend(std::iter::repeat_n(0x40u8, PLE_ROW_WIDTH));
        let table = PleNgramTable::from_owned(data, 2, 0x4000);
        let mut out = [0.0f32; PLE_ROW_WIDTH];
        table.gather_token_ple_f32(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], &mut out);
        // sum = 8*1.0 + 8*2.0 = 24.0, times scalar 2.0 = 48.0 exactly.
        assert!(out.iter().all(|&v| v == 48.0));
        // Negative + subnormal row: 0xBE (-1.75) and 0x01 (2^-9).
        let mut data2 = vec![0xBEu8; PLE_ROW_WIDTH];
        data2.extend(std::iter::repeat_n(0x01u8, PLE_ROW_WIDTH));
        let t2 = PleNgramTable::from_owned(data2, 2, 0x3F80);
        let mut o2 = [0.0f32; PLE_ROW_WIDTH];
        t2.gather_token_ple_f32(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1], &mut o2);
        let expect = 8.0 * -1.75 + 8.0 * 0.001953125;
        assert_eq!(o2[0], expect);
        assert_eq!(o2[127], expect);
    }

    #[test]
    fn gather_matches_hashed_rows() {
        let table = tiny_table();
        let w = [7u32, 8, 9, 10];
        let mut rows = [0u64; PLE_NUM_HEADS];
        hash_ngram_rows(&w, table.n_rows(), &mut rows);
        let mut via_window = [0.0f32; PLE_ROW_WIDTH];
        let mut via_gather = [0.0f32; PLE_ROW_WIDTH];
        table.gather_token_window_f32(&w, &mut via_window);
        table.gather_token_ple_f32(&rows, &mut via_gather);
        // NaN-safe compare: the synthetic table contains E4M3 NaN bytes.
        assert!(via_window.iter().zip(&via_gather).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn dflash2_prefetch_queue_ordering_and_bounds() {
        let table = tiny_table();
        let mut q = PlePrefetchQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.prefetch_next(&table), None, "empty queue never blocks");
        // DFlash2 drafter hints arrive ahead of the verify step.
        q.hint_tokens(&[10, 11, 12]);
        q.hint_tokens(&[13]);
        assert_eq!(q.len(), 4);
        assert_eq!(q.prefetch_next(&table), Some(10));
        assert_eq!(q.prefetch_next(&table), Some(11));
        assert_eq!(q.len(), 2);
        // Overflow drops oldest, keeps newest, stays bounded.
        let many: Vec<u32> = (0..(PLE_PREFETCH_DEPTH as u32 + 5)).collect();
        q.hint_tokens(&many);
        assert_eq!(q.len(), PLE_PREFETCH_DEPTH);
        let dropped = 2 + many.len() - PLE_PREFETCH_DEPTH; // oldest dropped: [12, 13] then many[..dropped-2]
        let mut seen = Vec::with_capacity(q.len());
        while let Some(t) = q.prefetch_next(&table) {
            seen.push(t);
        }
        assert_eq!(seen.first().copied(), many.get(dropped - 2).copied());
        assert_eq!(seen.last().copied(), Some(many[many.len() - 1]));
        assert_eq!(seen.len(), PLE_PREFETCH_DEPTH);
        q.drain(&table);
        assert!(q.is_empty());
    }

    #[test]
    fn mmap_store_reads_same_bytes_as_owned() {
        // Synthetic file-backed table must gather identically to the in-memory one.
        let table = tiny_table();
        let path = std::env::temp_dir().join("ferrite_ple_ngram_test.bin");
        let data: Vec<u8> = match &table.store {
            Store::Owned(v) => v.clone(),
            Store::Mmap(_) => unreachable!(),
        };
        std::fs::write(&path, &data).unwrap();
        let mapped = PleNgramTable::open_mmap(&path, 0, data.len() as u64, 0x3F80).unwrap();
        let mut o1 = [0.0f32; PLE_ROW_WIDTH];
        let mut o2 = [0.0f32; PLE_ROW_WIDTH];
        let rows = [3u64, 17, 0, 31, 2, 9, 4, 22, 11, 6, 28, 1, 19, 13, 7, 25];
        table.gather_token_ple_f32(&rows, &mut o1);
        mapped.gather_token_ple_f32(&rows, &mut o2);
        // NaN-safe compare (synthetic table contains E4M3 NaN bytes).
        assert!(o1.iter().zip(&o2).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(mapped.touch_row(5), table.touch_row(5));
        let _ = mapped.touch_row(999_999); // wraps modulo n_rows
        std::fs::remove_file(&path).ok();
    }
}
