//! Content-hashed `HybridPrefixCache`: a radix/hash block table keyed by
//! `(parent_hash, 4_token_chunk)` plus a hybrid checkpoint slot table that
//! clamps prefix hits strictly to the deepest valid GDN/conv checkpoint,
//! with O(log N) LRU eviction.
//!
//! The cache stores KV *identity*, not KV bytes: a hit tells the engine
//! which token prefix and which GDN/conv checkpoint state can be reused, so
//! a resumed sequence never recomputes a shared prefill. No GPU, no HTTP
//! (ADR 0001).

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

/// Content hash of one 4-token chunk chained onto its parent's hash.
pub type ChunkHash = u64;

/// Root parent hash: the empty prefix.
pub const ROOT_HASH: ChunkHash = 0;

/// GDN/conv checkpoint captured at a chunk boundary. `token_end` is the
/// absolute token position after the chunk; `gdn_ping_pong` and
/// `ring_cursor` mirror [`crate::pool::SeqKvState`] so a resumed sequence
/// lands on the exact plane and ring slot the checkpoint froze.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Checkpoint {
    /// Absolute token position after the checkpointed chunk.
    pub token_end: usize,
    /// GDN ping-pong parity bit at the boundary.
    pub gdn_ping_pong: u8,
    /// Rolling conv/QSA-tail ring cursor at the boundary.
    pub ring_cursor: usize,
}

/// A cache hit clamped to the deepest valid checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct CacheHit {
    /// Tokens the hit covers (always a multiple of 4).
    pub matched_tokens: usize,
    /// Checkpoint state to resume from.
    pub checkpoint: Checkpoint,
    /// Matched 4-token chunks whose content is cached but whose boundary
    /// carries no valid checkpoint (the clamped tail).
    pub clamped_chunks: usize,
}

#[derive(Clone, Debug)]
struct CacheNode {
    /// Block-table key: `(parent_hash, chunk)`.
    key: (ChunkHash, [u32; 4]),
    /// Content hash `chunk_hash(parent_hash, chunk)`; the next chain link.
    hash: ChunkHash,
    /// Absolute token position after this chunk.
    token_end: usize,
    /// Hybrid checkpoint slot id, or `None` for pure content (never a hit).
    slot: Option<usize>,
}

/// Content-hashed hybrid prefix cache.
///
/// "Hybrid" = two cooperating tables:
/// - the hash block table `by_hash`, keyed by `(parent_hash, 4_token_chunk)`
///   for O(1) chunk lookup, and
/// - the checkpoint slot table `slots`, holding the GDN/conv state captures;
///   lookups clamp strictly to the deepest node whose slot is valid, so a KV
///   prefix hit can never resume from a state the GDN plane cannot reproduce.
///
/// Eviction is LRU (oldest last-touched node first) at O(log N) per touch
/// and eviction via a `BTreeMap` touch counter. Node ids are stable (an
/// evicted id is recycled), so LRU entries never dangle.
#[derive(Clone, Debug)]
pub struct HybridPrefixCache {
    max_nodes: usize,
    by_hash: HashMap<(ChunkHash, [u32; 4]), usize>,
    /// Node id -> node; `None` marks a recycled (free) id.
    nodes: Vec<Option<CacheNode>>,
    free_ids: Vec<usize>,
    /// Checkpoint slot table: slot id -> checkpoint, `None` = free slot.
    slots: Vec<Option<Checkpoint>>,
    free_slots: Vec<usize>,
    /// LRU: touch counter -> node id (BTreeMap: O(log N) oldest-first).
    lru: BTreeMap<u64, usize>,
    /// Node id -> its current touch counter (makes move-to-front O(log N)).
    lru_of: Vec<u64>,
    lru_counter: u64,
    n_live: usize,
}

impl HybridPrefixCache {
    /// Cache at most `max_nodes` chunks.
    pub fn new(max_nodes: usize) -> Self {
        assert!(max_nodes > 0, "max_nodes must be positive");
        Self {
            max_nodes,
            by_hash: HashMap::new(),
            nodes: Vec::new(),
            free_ids: Vec::new(),
            slots: Vec::new(),
            free_slots: Vec::new(),
            lru: BTreeMap::new(),
            lru_of: Vec::new(),
            lru_counter: 0,
            n_live: 0,
        }
    }

    pub fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Live node count.
    pub fn len(&self) -> usize {
        self.n_live
    }

    pub fn is_empty(&self) -> bool {
        self.n_live == 0
    }

    fn touch(&mut self, node: usize) {
        self.lru_counter += 1;
        if let Some(&old) = self.lru_of.get(node) {
            if old != 0 {
                self.lru.remove(&old);
            }
        }
        self.lru_of[node] = self.lru_counter;
        self.lru.insert(self.lru_counter, node);
    }

    fn alloc_id(&mut self) -> usize {
        match self.free_ids.pop() {
            Some(id) => id,
            None => {
                let id = self.nodes.len();
                self.nodes.push(None);
                self.lru_of.push(0);
                id
            }
        }
    }

    fn alloc_slot(&mut self, cp: Checkpoint) -> usize {
        match self.free_slots.pop() {
            Some(s) => {
                self.slots[s] = Some(cp);
                s
            }
            None => {
                self.slots.push(Some(cp));
                self.slots.len() - 1
            }
        }
    }

    /// Insert one 4-token chunk chained onto `parent_hash`.
    ///
    /// `checkpoint` marks the boundary as a valid GDN/conv checkpoint (a hit
    /// may clamp to it); `None` stores pure content. Re-inserting the same
    /// `(parent_hash, chunk)` is idempotent and upgrades a missing
    /// checkpoint. Evicts the LRU node when the cache is full. Returns the
    /// node id.
    pub fn insert_chunk(
        &mut self,
        parent_hash: ChunkHash,
        chunk: [u32; 4],
        token_end: usize,
        checkpoint: Option<Checkpoint>,
    ) -> usize {
        let key = (parent_hash, chunk);
        if let Some(&existing) = self.by_hash.get(&key) {
            if checkpoint.is_some() && self.nodes[existing].as_ref().unwrap().slot.is_none() {
                let cp = checkpoint.unwrap();
                let slot = self.alloc_slot(cp);
                self.nodes[existing].as_mut().unwrap().slot = Some(slot);
            }
            self.touch(existing);
            return existing;
        }
        while self.n_live >= self.max_nodes {
            self.evict_lru();
        }
        let id = self.alloc_id();
        let slot = checkpoint.map(|cp| self.alloc_slot(cp));
        let hash = chunk_hash(parent_hash, &chunk);
        self.nodes[id] = Some(CacheNode { key, hash, token_end, slot });
        self.by_hash.insert(key, id);
        self.n_live += 1;
        self.touch(id);
        id
    }

    /// Look up the longest cached prefix of `tokens` (whole 4-token chunks
    /// from position 0) and clamp the hit strictly to the deepest node whose
    /// checkpoint slot is valid.
    ///
    /// Returns `None` when not even the first chunk is cached, or when no
    /// matched chunk carries a checkpoint. Chunks past the deepest valid
    /// checkpoint are reported as `clamped_chunks`: their content is cached,
    /// but a resume may only start from the checkpoint.
    pub fn lookup(&mut self, tokens: &[u32]) -> Option<CacheHit> {
        assert!(tokens.len() % 4 == 0, "prefix lookups are whole 4-token chunks");
        let mut parent_hash = ROOT_HASH;
        let mut best: Option<CacheHit> = None;
        let mut matched_chunks = 0usize;
        for chunk in tokens.chunks_exact(4) {
            let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let Some(&node) = self.by_hash.get(&(parent_hash, arr)) else { break };
            let node_ref = self.nodes[node].as_ref().unwrap();
            matched_chunks += 1;
            if let Some(slot) = node_ref.slot {
                let cp = self.slots[slot]?;
                best = Some(CacheHit {
                    matched_tokens: node_ref.token_end,
                    checkpoint: cp,
                    clamped_chunks: 0,
                });
            }
            parent_hash = node_ref.hash;
            self.touch(node);
        }
        let mut hit = best?;
        hit.clamped_chunks = matched_chunks.saturating_sub(hit.matched_tokens / 4);
        Some(hit)
    }

    /// Evict the least-recently-touched node and free its checkpoint slot.
    fn evict_lru(&mut self) {
        let Some((&_, &victim)) = self.lru.iter().next() else { return };
        self.lru.pop_first();
        self.lru_of[victim] = 0;
        let node = self.nodes[victim].take().expect("live node");
        self.by_hash.remove(&node.key);
        if let Some(slot) = node.slot {
            self.slots[slot] = None;
            self.free_slots.push(slot);
        }
        self.free_ids.push(victim);
        self.n_live -= 1;
    }
}

/// FNV-1a fold of `(parent_hash, 4-token chunk)` into one 64-bit content
/// hash. Deterministic across runs; no external hasher dependency.
pub fn chunk_hash(parent: ChunkHash, chunk: &[u32; 4]) -> ChunkHash {
    let mut h = parent ^ 0xcbf2_9ce4_8422_2325;
    for &tok in chunk {
        h ^= u64::from(tok);
        h = h.wrapping_mul(0x0001_0000_01b3);
        h ^= h >> 33;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cp(token_end: usize, parity: u8, cursor: usize) -> Checkpoint {
        Checkpoint { token_end, gdn_ping_pong: parity, ring_cursor: cursor }
    }

    #[test]
    fn chunk_hash_is_deterministic_and_position_sensitive() {
        let a = chunk_hash(ROOT_HASH, &[1, 2, 3, 4]);
        let b = chunk_hash(ROOT_HASH, &[1, 2, 3, 4]);
        assert_eq!(a, b, "same (parent, chunk) must hash identically");
        assert_ne!(a, chunk_hash(1, &[1, 2, 3, 4]), "parent hash must enter the key");
        assert_ne!(a, chunk_hash(ROOT_HASH, &[1, 2, 3, 5]), "chunk content must enter the key");
        // Chain sensitivity: same chunk under two parents differs.
        let h = chunk_hash(ROOT_HASH, &[1, 2, 3, 4]);
        assert_ne!(chunk_hash(h, &[1, 2, 3, 4]), chunk_hash(ROOT_HASH, &[1, 2, 3, 4]));
    }

    #[test]
    fn lookup_clamps_to_deepest_valid_checkpoint() {
        let mut c = HybridPrefixCache::new(16);
        // Chunk 0: pure content. Chunk 1: the only valid checkpoint.
        // Chunk 2: pure content past the checkpoint.
        c.insert_chunk(ROOT_HASH, [10, 11, 12, 13], 4, None);
        let h0 = chunk_hash(ROOT_HASH, &[10, 11, 12, 13]);
        c.insert_chunk(h0, [14, 15, 16, 17], 8, Some(cp(8, 1, 8)));
        let h1 = chunk_hash(h0, &[14, 15, 16, 17]);
        c.insert_chunk(h1, [18, 19, 20, 21], 12, None);

        // Full 12-token lookup: 3 chunks match by content, but the hit
        // clamps strictly to chunk 1's checkpoint (8 tokens, 1 clamped).
        let hit = c.lookup(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]).unwrap();
        assert_eq!(hit.matched_tokens, 8);
        assert_eq!(hit.checkpoint, cp(8, 1, 8));
        assert_eq!(hit.clamped_chunks, 1);

        // Prefix ending exactly at the checkpoint: exact hit, nothing clamped.
        let hit = c.lookup(&[10, 11, 12, 13, 14, 15, 16, 17]).unwrap();
        assert_eq!(hit.matched_tokens, 8);
        assert_eq!(hit.clamped_chunks, 0);

        // Prefix before the checkpoint: content matches but no valid
        // checkpoint in range -> no hit (a resume must not skip the GDN state).
        assert_eq!(c.lookup(&[10, 11, 12, 13]), None);

        // Unknown first chunk: no hit at all.
        assert_eq!(c.lookup(&[99, 99, 99, 99]), None);
    }

    #[test]
    fn lru_eviction_frees_the_oldest_node() {
        let mut c = HybridPrefixCache::new(3);
        let h0 = chunk_hash(ROOT_HASH, &[1, 2, 3, 4]);
        let h1 = chunk_hash(h0, &[5, 6, 7, 8]);
        let h2 = chunk_hash(h1, &[9, 10, 11, 12]);
        c.insert_chunk(ROOT_HASH, [1, 2, 3, 4], 4, Some(cp(4, 1, 4)));
        c.insert_chunk(h0, [5, 6, 7, 8], 8, Some(cp(8, 0, 8)));
        c.insert_chunk(h1, [9, 10, 11, 12], 12, Some(cp(12, 1, 12)));
        assert_eq!(c.len(), 3);

        // Touch chunk 0 so chunk 1 becomes the LRU victim.
        assert!(c.lookup(&[1, 2, 3, 4]).is_some());
        // Insert a 4th chunk: chunk 1 must be evicted, chunk 0 kept.
        c.insert_chunk(h2, [13, 14, 15, 16], 16, None);
        assert_eq!(c.len(), 3, "cache stays at max_nodes");
        // The chain through chunk 1 now stops at chunk 0's checkpoint.
        let hit = c.lookup(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(hit.matched_tokens, 4, "evicted chunk 1 ends the match at chunk 0");
        assert!(c.lookup(&[1, 2, 3, 4]).is_some(), "touched chunk 0 survived");
    }

    #[test]
    fn reinsert_same_content_is_idempotent_and_upgrades_checkpoint() {
        let mut c = HybridPrefixCache::new(8);
        let n0 = c.insert_chunk(ROOT_HASH, [1, 2, 3, 4], 4, None);
        let n1 = c.insert_chunk(ROOT_HASH, [1, 2, 3, 4], 4, Some(cp(4, 0, 4)));
        assert_eq!(n0, n1, "same (parent, chunk) reuses the node");
        assert_eq!(c.len(), 1);
        let hit = c.lookup(&[1, 2, 3, 4]).unwrap();
        assert_eq!(hit.checkpoint, cp(4, 0, 4), "re-insert upgraded the checkpoint");
    }

    #[test]
    fn eviction_frees_checkpoint_slots_for_reuse() {
        let mut c = HybridPrefixCache::new(2);
        let h0 = chunk_hash(ROOT_HASH, &[1, 2, 3, 4]);
        c.insert_chunk(ROOT_HASH, [1, 2, 3, 4], 4, Some(cp(4, 0, 4)));
        c.insert_chunk(h0, [5, 6, 7, 8], 8, Some(cp(8, 1, 8)));
        let slots_after_two = c.slots.len();
        // Evict one node: its slot goes back to the free pool, not grown.
        c.insert_chunk(chunk_hash(h0, &[5, 6, 7, 8]), [9, 10, 11, 12], 12, Some(cp(12, 0, 12)));
        assert_eq!(c.len(), 2);
        assert!(c.slots.len() <= slots_after_two + 1, "slots are recycled, not leaked");
    }
}