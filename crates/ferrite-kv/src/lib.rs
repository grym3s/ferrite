//! Paged QSA KV pool (`i8` and `i4r`), GDN ping-pong state, and hybrid prefix cache sizing.

use serde::Serialize;

/// Supported KV cache row encodings on `gfx1201`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum KvDtype {
    /// Standard `i8`: `2 * head_dim + 4` bytes per token per KV head (`516 B` at `head_dim=256`).
    I8,
    /// Rotated 4-bit KV (`i4r`): `head_dim + 4` bytes per token per KV head (`260 B` at `head_dim=256`, +88% pool).
    I4R,
    /// Uncompressed BF16 (`4 * head_dim` bytes per token per KV head).
    Bf16,
}

impl KvDtype {
    /// Serving KV dtype selected by `FERRITE_QSA_KV_DTYPE` (`i4r` opts into
    /// the rotated 4-bit page layout end to end; anything else, including
    /// unset, keeps the `i8` default).
    pub fn from_env() -> Self {
        match std::env::var("FERRITE_QSA_KV_DTYPE").ok().as_deref() {
            Some("i4r") => Self::I4R,
            _ => Self::I8,
        }
    }

    /// Exact bytes per token per KV head per layer (K + V combined).
    pub const fn row_bytes_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::I8 => 2 * head_dim + 4,
            Self::I4R => head_dim + 4,
            Self::Bf16 => 4 * head_dim,
        }
    }
}

/// Exact KV pool capacity calculator for `Qwen4-35B-A3B` QSA layers (`block_size = 4`, `bkey = 64 B/tok/layer`).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct QsaKvGeometry {
    pub n_qsa_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub indexer_head_dim: usize,
    pub kv_dtype: KvDtype,
}

impl QsaKvGeometry {
    pub const fn qwen4_35b_a3b(kv_dtype: KvDtype) -> Self {
        Self {
            n_qsa_layers: 10,
            n_kv_heads: 2,
            head_dim: 256,
            block_size: 4,
            indexer_head_dim: 128,
            kv_dtype,
        }
    }

    /// Bytes per token across all QSA layers (`kv_attn` + `kv_qsa_bkey`).
    pub const fn bytes_per_token(&self) -> usize {
        let attn_bytes = self.n_qsa_layers * self.n_kv_heads * self.kv_dtype.row_bytes_per_head(self.head_dim);
        // One pooled BF16 indexer block key (`indexer_head_dim * 2 B`) amortized over `block_size` tokens.
        let bkey_bytes = self.n_qsa_layers * (self.indexer_head_dim * 2 / self.block_size);
        attn_bytes + bkey_bytes
    }

    /// Maximum tokens that fit inside `vram_kv_bytes`, rounded down to whole `block_size` pages.
    pub const fn max_tokens_for_bytes(&self, vram_kv_bytes: u64) -> u64 {
        let bpt = self.bytes_per_token() as u64;
        if bpt == 0 {
            return 0;
        }
        let blocks = (vram_kv_bytes / bpt) / (self.block_size as u64);
        blocks * (self.block_size as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_i8_vs_i4r_capacity_matches_geometry_targets() {
        let i8_geom = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8);
        let i4r_geom = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I4R);
        // i8: 10 * 2 * 516 + 10 * 64 = 10,320 + 640 = 10,960 B/tok
        assert_eq!(i8_geom.bytes_per_token(), 10_960);
        // i4r: 10 * 2 * 260 + 10 * 64 = 5,200 + 640 = 5,840 B/tok (+87.7% tokens!)
        assert_eq!(i4r_geom.bytes_per_token(), 5_840);
        let elastic_7_5_gib: u64 = 7_500 * 1024 * 1024;
        assert!(i8_geom.max_tokens_for_bytes(elastic_7_5_gib) >= 655_360);
        assert!(i4r_geom.max_tokens_for_bytes(elastic_7_5_gib) >= 1_250_000);
    }
}

// Wave 2 Slice C: paged KV pool + hybrid prefix cache. Declared after the
// geometry section on purpose — `map/objects/kv-geometry.md` cites the line
// numbers above, and the crate boundary rules forbid editing `map/` here.
pub mod i4r;
pub mod pool;
pub mod prefix_cache;

pub use pool::{
    CowDetach, NO_PAGE, PageId, PageLayout, PagedKvPool, PoolError, SeqId, SeqKvState,
    WriteAllocOutcome,
};
pub use prefix_cache::{CacheHit, Checkpoint, ChunkHash, HybridPrefixCache, chunk_hash};
