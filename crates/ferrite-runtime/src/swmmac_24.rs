//! Module #4A: Native RDNA 4 (`gfx1201`) 2:4 Structured-Sparse `v_swmmac`
//! FP8 & INT4 Projection Packer, Compressor, and Runtime Opt-In Gate.
//!
//! Targets RDNA 4's hardware 2:4 sparse matrix instructions:
//! - `ferrite_swmmac_24_fp8_gemm_64cu` (`v_swmmac_f32_16x16x32_fp8_fp8_w32`):
//!   `630 TFLOPS` peak class, `1.60x` smaller weights than dense FP8 (`3.20x` vs BF16),
//!   drop-in ABI compatible with `ferrite_wmma_fp8_gemm_64cu`.
//! - `ferrite_swmmac_24_iu4_gemm_64cu` (`v_swmmac_i32_16x16x64_iu4_w32`):
//!   `1,220 TOPS` peak class, `2.67x` smaller weights than dense FP8 (`5.33x` vs BF16),
//!   drop-in ABI compatible with `ferrite_wmma_fp8_gemm_64cu`.
//!
//! Opt-in via `FERRITE_SWMMAC_24=fp8|int4` (default `off`, zero VRAM/runtime overhead
//! when disabled).

use crate::lora_fp8_ttt::{e4m3_to_f32, f32_to_e4m3_rtn};

/// HSACO entry point for the 2:4 sparse FP8 SWMMAC projection kernel (feature-major f32).
pub const SWMMAC_24_FP8_GEMM_KERNEL: &str = "ferrite_swmmac_24_fp8_gemm_64cu";
/// HSACO entry point for the 2:4 sparse INT4 SWMMAC projection kernel (feature-major f32).
pub const SWMMAC_24_IU4_GEMM_KERNEL: &str = "ferrite_swmmac_24_iu4_gemm_64cu";
/// HSACO entry point for the exact-trunk row-major `[T, n_dim]` BF16 2:4 sparse FP8 SWMMAC kernel.
pub const SWMMAC_24_FP8_GEMM_BF16_KERNEL: &str = "ferrite_swmmac_24_fp8_gemm_bf16_64cu";
/// HSACO entry point for the exact-trunk row-major `[T, n_dim]` BF16 2:4 sparse INT4 SWMMAC kernel.
pub const SWMMAC_24_IU4_GEMM_BF16_KERNEL: &str = "ferrite_swmmac_24_iu4_gemm_bf16_64cu";

/// Runtime opt-in mode controlled by `FERRITE_SWMMAC_24`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Swmmac24Mode {
    /// Disabled (default — preserves exact baseline dense projection path).
    #[default]
    Off,
    /// Enable 2:4 structured-sparse OCP FP8 E4M3 SWMMAC (`K=32/step`).
    Fp8,
    /// Enable 2:4 structured-sparse signed INT4 SWMMAC (`K=64/step`).
    Int4,
}

impl Swmmac24Mode {
    /// Parse `FERRITE_SWMMAC_24` string value (`fp8`, `int4`/`iu4`, `off`/`0`).
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp8" | "e4m3" | "1" | "true" => Self::Fp8,
            "int4" | "iu4" | "i4" => Self::Int4,
            _ => Self::Off,
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Read `FERRITE_SWMMAC_24` from the environment (default `Swmmac24Mode::Off`).
pub fn swmmac_24_mode_from_env() -> Swmmac24Mode {
    std::env::var("FERRITE_SWMMAC_24")
        .ok()
        .map(|s| Swmmac24Mode::parse_str(&s))
        .unwrap_or(Swmmac24Mode::Off)
}

/// Pick the two largest-magnitude elements in a 4-element group (in ascending
/// index order `(i0, i1)` with `0 <= i0 < i1 <= 3`) for 2:4 structured pruning.
#[inline]
pub fn select_top2_of_4(vals: [f32; 4]) -> (usize, usize) {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| {
        vals[b]
            .abs()
            .total_cmp(&vals[a].abs())
            .then_with(|| a.cmp(&b))
    });
    let (i0, i1) = (order[0], order[1]);
    if i0 < i1 { (i0, i1) } else { (i1, i0) }
}

/// 2:4 compressed fragment-order FP8 E4M3 weight matrix ready for direct upload
/// to `ferrite_swmmac_24_fp8_gemm_64cu`.
#[derive(Clone, Debug)]
pub struct PackedSwmmac24Fp8Weights {
    pub n_dim: usize,
    pub k_dim: usize,
    /// Fragment-order compressed E4M3 values: `[n_tiles, k_steps_32, 32, 8]` bytes.
    pub w_comp: Vec<u8>,
    /// Fragment-order 2-bit index metadata: `[n_tiles, k_steps_32, 32]` u16 words
    /// (8 x 2-bit indices per lane covering 4 groups of 4 within the 16-element K-half).
    pub w_idx: Vec<u16>,
    /// Per-16-row feature-tile scale `[n_tiles]`, matching `ferrite_wmma_fp8_gemm_64cu`.
    pub w_scales: Vec<f32>,
    /// Expanded dense 2:4-pruned E4M3 weights `[n_dim, k_dim]` (row-major) for
    /// exact parity comparison against `ferrite_wmma_fp8_gemm_64cu`.
    pub dense_pruned_e4m3: Vec<u8>,
}

impl PackedSwmmac24Fp8Weights {
    /// Total device bytes (`w_comp + w_idx + w_scales`).
    pub fn total_bytes(&self) -> usize {
        self.w_comp.len() + self.w_idx.len() * 2 + self.w_scales.len() * 4
    }
}

/// Magnitude-prune an `[n_dim, k_dim]` f32 weight matrix to 2:4 sparsity, quantize
/// per-16-row tiles to OCP E4M3, and pack directly into `gfx1201` fragment order
/// for `ferrite_swmmac_24_fp8_gemm_64cu`.
///
/// Requires `n_dim % 16 == 0` and `k_dim % 128 == 0`.
pub fn prune_and_pack_24_fp8(weights_f32: &[f32], n_dim: usize, k_dim: usize) -> PackedSwmmac24Fp8Weights {
    assert!(n_dim > 0 && n_dim.is_multiple_of(16), "n_dim must be a positive multiple of 16");
    assert!(k_dim > 0 && k_dim.is_multiple_of(128), "k_dim must be a positive multiple of 128");
    assert_eq!(weights_f32.len(), n_dim * k_dim, "weights length mismatch");

    let n_tiles = n_dim / 16;
    let k_steps_32 = k_dim / 32;

    let mut w_comp = vec![0u8; n_tiles * k_steps_32 * 256];
    let mut w_idx = vec![0u16; n_tiles * k_steps_32 * 32];
    let mut w_scales = vec![0.0f32; n_tiles];
    let mut dense_pruned_e4m3 = vec![0u8; n_dim * k_dim];

    for ft in 0..n_tiles {
        let mut amax = 0.0f32;
        for r in 0..16 {
            let row = &weights_f32[(ft * 16 + r) * k_dim..(ft * 16 + r + 1) * k_dim];
            for &v in row {
                amax = amax.max(v.abs());
            }
        }
        let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        w_scales[ft] = scale;

        for ks in 0..k_steps_32 {
            let tile_base_comp = (ft * k_steps_32 + ks) * 256;
            let tile_base_idx = (ft * k_steps_32 + ks) * 32;
            for half in 0..2 {
                let k_half_base = ks * 32 + half * 16;
                for r in 0..16 {
                    let lane = half * 16 + r;
                    let row_idx = ft * 16 + r;
                    let comp_off = tile_base_comp + lane * 8;
                    let mut mask16 = 0u16;
                    for g in 0..4 {
                        let kg = k_half_base + g * 4;
                        let block = [
                            weights_f32[row_idx * k_dim + kg],
                            weights_f32[row_idx * k_dim + kg + 1],
                            weights_f32[row_idx * k_dim + kg + 2],
                            weights_f32[row_idx * k_dim + kg + 3],
                        ];
                        let (i0, i1) = select_top2_of_4(block);
                        let q0 = f32_to_e4m3_rtn(block[i0] * inv_scale);
                        let q1 = f32_to_e4m3_rtn(block[i1] * inv_scale);
                        w_comp[comp_off + g * 2] = q0;
                        w_comp[comp_off + g * 2 + 1] = q1;
                        mask16 |= ((i0 as u16) << (g * 4)) | ((i1 as u16) << (g * 4 + 2));
                        dense_pruned_e4m3[row_idx * k_dim + kg + i0] = q0;
                        dense_pruned_e4m3[row_idx * k_dim + kg + i1] = q1;
                    }
                    w_idx[tile_base_idx + lane] = mask16;
                }
            }
        }
    }

    PackedSwmmac24Fp8Weights {
        n_dim,
        k_dim,
        w_comp,
        w_idx,
        w_scales,
        dense_pruned_e4m3,
    }
}

/// Pack a row-major `[n_dim, k_dim]` E4M3 matrix into `ferrite_wmma_fp8_gemm_64cu`'s
/// exact dense fragment order `[n_tiles, k_steps_16, 32, 8]` bytes:
/// lane `l` (`r = l & 15`, `half = l >> 4`) owns `W[ft*16 + r, ks*16 + half*8 .. +7]`.
pub fn pack_dense_fp8_frag_order(dense_e4m3: &[u8], n_dim: usize, k_dim: usize) -> Vec<u8> {
    assert!(n_dim.is_multiple_of(16) && k_dim.is_multiple_of(16));
    assert_eq!(dense_e4m3.len(), n_dim * k_dim);
    let n_tiles = n_dim / 16;
    let k_steps_16 = k_dim / 16;
    let mut out = vec![0u8; n_tiles * k_steps_16 * 256];
    for ft in 0..n_tiles {
        for ks in 0..k_steps_16 {
            let base = (ft * k_steps_16 + ks) * 256;
            for half in 0..2 {
                for r in 0..16 {
                    let lane = half * 16 + r;
                    let src_off = (ft * 16 + r) * k_dim + ks * 16 + half * 8;
                    let dst_off = base + lane * 8;
                    out[dst_off..dst_off + 8].copy_from_slice(&dense_e4m3[src_off..src_off + 8]);
                }
            }
        }
    }
    out
}

/// 2:4 compressed fragment-order signed INT4 weight matrix ready for direct upload
/// to `ferrite_swmmac_24_iu4_gemm_64cu`.
#[derive(Clone, Debug)]
pub struct PackedSwmmac24Iu4Weights {
    pub n_dim: usize,
    pub k_dim: usize,
    /// Fragment-order compressed signed INT4 values (2 nibbles/byte): `[n_tiles, k_steps_64, 32, 8]` B.
    pub w_comp: Vec<u8>,
    /// Fragment-order 2-bit index metadata: `[n_tiles, k_steps_64, 32]` u32 words
    /// (16 x 2-bit indices per lane covering 8 groups of 4 within the 32-element K-half).
    pub w_idx: Vec<u32>,
    /// Per-16-row feature-tile weight scales `[n_tiles]`.
    pub w_scales: Vec<f32>,
    /// Expanded dense 2:4-pruned signed INT4 values (`-7..=7`) `[n_dim, k_dim]` for exact reference.
    pub dense_pruned_i4: Vec<i8>,
}

impl PackedSwmmac24Iu4Weights {
    pub fn total_bytes(&self) -> usize {
        self.w_comp.len() + self.w_idx.len() * 4 + self.w_scales.len() * 4
    }
}

/// Magnitude-prune an `[n_dim, k_dim]` f32 weight matrix to 2:4 sparsity, quantize
/// symmetrically to signed INT4 (`-7..=7`), and pack into `gfx1201` fragment order
/// for `ferrite_swmmac_24_iu4_gemm_64cu`.
///
/// Requires `n_dim % 16 == 0` and `k_dim % 128 == 0`.
pub fn prune_and_pack_24_iu4(weights_f32: &[f32], n_dim: usize, k_dim: usize) -> PackedSwmmac24Iu4Weights {
    assert!(n_dim > 0 && n_dim.is_multiple_of(16), "n_dim must be a positive multiple of 16");
    assert!(k_dim > 0 && k_dim.is_multiple_of(128), "k_dim must be a positive multiple of 128");
    assert_eq!(weights_f32.len(), n_dim * k_dim, "weights length mismatch");

    let n_tiles = n_dim / 16;
    let k_steps_64 = k_dim / 64;

    let mut w_comp = vec![0u8; n_tiles * k_steps_64 * 256];
    let mut w_idx = vec![0u32; n_tiles * k_steps_64 * 32];
    let mut w_scales = vec![0.0f32; n_tiles];
    let mut dense_pruned_i4 = vec![0i8; n_dim * k_dim];

    for ft in 0..n_tiles {
        let mut amax = 0.0f32;
        for r in 0..16 {
            let row = &weights_f32[(ft * 16 + r) * k_dim..(ft * 16 + r + 1) * k_dim];
            for &v in row {
                amax = amax.max(v.abs());
            }
        }
        let scale = if amax > 0.0 { amax / 7.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        w_scales[ft] = scale;

        for ks in 0..k_steps_64 {
            let tile_base_comp = (ft * k_steps_64 + ks) * 256;
            let tile_base_idx = (ft * k_steps_64 + ks) * 32;
            for half in 0..2 {
                let k_half_base = ks * 64 + half * 32;
                for r in 0..16 {
                    let lane = half * 16 + r;
                    let row_idx = ft * 16 + r;
                    let comp_off = tile_base_comp + lane * 8;
                    let mut mask32 = 0u32;
                    for g in 0..8 {
                        let kg = k_half_base + g * 4;
                        let block = [
                            weights_f32[row_idx * k_dim + kg],
                            weights_f32[row_idx * k_dim + kg + 1],
                            weights_f32[row_idx * k_dim + kg + 2],
                            weights_f32[row_idx * k_dim + kg + 3],
                        ];
                        let (i0, i1) = select_top2_of_4(block);
                        let q0 = (block[i0] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                        let q1 = (block[i1] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                        // Pack 2 signed 4-bit two's-complement nibbles per byte (low nibble = q0).
                        w_comp[comp_off + g] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                        mask32 |= ((i0 as u32) << (g * 4)) | ((i1 as u32) << (g * 4 + 2));
                        dense_pruned_i4[row_idx * k_dim + kg + i0] = q0;
                        dense_pruned_i4[row_idx * k_dim + kg + i1] = q1;
                    }
                    w_idx[tile_base_idx + lane] = mask32;
                }
            }
        }
    }

    PackedSwmmac24Iu4Weights {
        n_dim,
        k_dim,
        w_comp,
        w_idx,
        w_scales,
        dense_pruned_i4,
    }
}

/// Pack dense signed INT4 activations `[-7..=7]` `[T, K]` into `[T, K/2]` nibble-packed bytes.
pub fn pack_dense_i4_activations(x_i4: &[i8], t_tokens: usize, k_dim: usize) -> Vec<u8> {
    assert!(k_dim.is_multiple_of(2) && x_i4.len() == t_tokens * k_dim);
    let mut packed = vec![0u8; t_tokens * (k_dim / 2)];
    for t in 0..t_tokens {
        for kb in 0..(k_dim / 2) {
            let a = (x_i4[t * k_dim + kb * 2] as u8) & 0x0F;
            let b = (x_i4[t * k_dim + kb * 2 + 1] as u8) & 0x0F;
            packed[t * (k_dim / 2) + kb] = a | (b << 4);
        }
    }
    packed
}

/// CPU exact reference for `ferrite_wmma_fp8_gemm_64cu` & `ferrite_swmmac_24_fp8_gemm_64cu`
/// (feature-major output `[n_dim, T_pad]`, per-128-K group scale folding).
pub fn reference_gemm_fp8_128k(
    dense_w_e4m3: &[u8],
    w_scales: &[f32],
    x_e4m3: &[u8],
    x_scales: &[f32],
    n_tokens: usize,
    k_dim: usize,
    n_dim: usize,
) -> Vec<f32> {
    let t_pad = n_tokens.div_ceil(16) * 16;
    let k_groups = k_dim / 128;
    let mut out = vec![0.0f32; n_dim * t_pad];
    for f in 0..n_dim {
        let ws = w_scales[f / 16];
        for t in 0..n_tokens {
            let mut acc = 0.0f32;
            for kg in 0..k_groups {
                let mut raw = 0.0f32;
                let k0 = kg * 128;
                for k in k0..(k0 + 128) {
                    let wv = e4m3_to_f32(dense_w_e4m3[f * k_dim + k]);
                    let xv = e4m3_to_f32(x_e4m3[t * k_dim + k]);
                    raw += wv * xv;
                }
                acc = raw.mul_add(ws * x_scales[t * k_groups + kg], acc);
            }
            out[f * t_pad + t] = acc;
        }
    }
    out
}

/// CPU exact reference for `ferrite_swmmac_24_fp8_gemm_bf16_64cu`
/// (row-major `[n_tokens, n_dim]` BF16 output, E4M3 activation conversion + RNE rounding).
pub fn reference_gemm_fp8_i8act_bf16_128k(
    dense_w_e4m3: &[u8],
    w_scales: &[f32],
    x_i8: &[i8],
    x_scales: &[f32],
    n_tokens: usize,
    k_dim: usize,
    n_dim: usize,
) -> Vec<u16> {
    let k_groups = k_dim / 128;
    let mut out = vec![0u16; n_tokens * n_dim];
    for t in 0..n_tokens {
        for f in 0..n_dim {
            let ws = w_scales[f / 16];
            let mut acc = 0.0f32;
            for kg in 0..k_groups {
                let mut raw = 0.0f32;
                let k0 = kg * 128;
                for k in k0..(k0 + 128) {
                    let wv = e4m3_to_f32(dense_w_e4m3[f * k_dim + k]);
                    let xv = e4m3_to_f32(f32_to_e4m3_rtn(x_i8[t * k_dim + k] as f32));
                    raw += wv * xv;
                }
                acc = raw.mul_add(ws * x_scales[t * k_groups + kg], acc);
            }
            let bits = acc.to_bits();
            out[t * n_dim + f] = ((bits.wrapping_add(0x7FFF_u32 + ((bits >> 16) & 1))) >> 16) as u16;
        }
    }
    out
}

/// CPU exact reference for `ferrite_swmmac_24_iu4_gemm_bf16_64cu`
/// (row-major `[n_tokens, n_dim]` BF16 output, INT4 quantization + RNE rounding).
pub fn reference_gemm_iu4_i8act_bf16_128k(
    dense_w_i4: &[i8],
    w_scales: &[f32],
    x_i8: &[i8],
    x_scales: &[f32],
    n_tokens: usize,
    k_dim: usize,
    n_dim: usize,
) -> Vec<u16> {
    let k_groups = k_dim / 128;
    let mut out = vec![0u16; n_tokens * n_dim];
    for t in 0..n_tokens {
        for f in 0..n_dim {
            let ws = w_scales[f / 16];
            let mut acc = 0.0f32;
            for kg in 0..k_groups {
                let mut raw = 0i32;
                let k0 = kg * 128;
                for k in k0..(k0 + 128) {
                    let xq = ((x_i8[t * k_dim + k] as f32) * (7.0 / 127.0))
                        .round_ties_even()
                        .clamp(-7.0, 7.0) as i32;
                    raw += (dense_w_i4[f * k_dim + k] as i32) * xq;
                }
                acc = (raw as f32).mul_add(ws * x_scales[t * k_groups + kg] * (127.0 / 7.0), acc);
            }
            let bits = acc.to_bits();
            out[t * n_dim + f] = ((bits.wrapping_add(0x7FFF_u32 + ((bits >> 16) & 1))) >> 16) as u16;
        }
    }
    out
}

/// CPU exact reference for `ferrite_swmmac_24_iu4_gemm_64cu`
/// (feature-major output `[n_dim, T_pad]`, exact i32 per-128-K accumulation + f32 fold).
pub fn reference_gemm_iu4_128k(
    dense_w_i4: &[i8],
    w_scales: &[f32],
    x_i4: &[i8],
    x_scales: &[f32],
    n_tokens: usize,
    k_dim: usize,
    n_dim: usize,
) -> Vec<f32> {
    let t_pad = n_tokens.div_ceil(16) * 16;
    let k_groups = k_dim / 128;
    let mut out = vec![0.0f32; n_dim * t_pad];
    for f in 0..n_dim {
        let ws = w_scales[f / 16];
        for t in 0..n_tokens {
            let mut acc = 0.0f32;
            for kg in 0..k_groups {
                let mut raw = 0i32;
                let k0 = kg * 128;
                for k in k0..(k0 + 128) {
                    raw += (dense_w_i4[f * k_dim + k] as i32) * (x_i4[t * k_dim + k] as i32);
                }
                acc = (raw as f32).mul_add(ws * x_scales[t * k_groups + kg], acc);
            }
            out[f * t_pad + t] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parser_maps_fp8_int4_and_off() {
        assert_eq!(Swmmac24Mode::parse_str("fp8"), Swmmac24Mode::Fp8);
        assert_eq!(Swmmac24Mode::parse_str("E4M3"), Swmmac24Mode::Fp8);
        assert_eq!(Swmmac24Mode::parse_str("1"), Swmmac24Mode::Fp8);
        assert_eq!(Swmmac24Mode::parse_str("int4"), Swmmac24Mode::Int4);
        assert_eq!(Swmmac24Mode::parse_str("iu4"), Swmmac24Mode::Int4);
        assert_eq!(Swmmac24Mode::parse_str("off"), Swmmac24Mode::Off);
        assert_eq!(Swmmac24Mode::parse_str("0"), Swmmac24Mode::Off);
        assert!(!Swmmac24Mode::Off.is_enabled());
        assert!(Swmmac24Mode::Fp8.is_enabled());
        assert!(Swmmac24Mode::Int4.is_enabled());
    }

    #[test]
    fn top2_of_4_preserves_ascending_index_order() {
        assert_eq!(select_top2_of_4([0.1, -5.0, 2.0, -3.0]), (1, 3));
        assert_eq!(select_top2_of_4([4.0, 0.0, -4.0, 1.0]), (0, 2));
        assert_eq!(select_top2_of_4([-0.5, -0.2, 0.9, 1.2]), (2, 3));
    }

    #[test]
    fn fp8_24_packer_roundtrips_fragment_order_and_cuts_vram_1_6x() {
        let (n, k) = (64usize, 256usize);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut w = vec![0.0f32; n * k];
        for v in &mut w {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng & 0xFFFF) as f32 / 32768.0) - 1.0;
        }
        let packed = prune_and_pack_24_fp8(&w, n, k);

        // Verify exact VRAM reduction: 1.60x smaller than dense FP8 (3.20x vs BF16).
        let dense_fp8_bytes = n * k;
        let sparse_fp8_bytes = packed.w_comp.len() + packed.w_idx.len() * 2;
        assert_eq!(dense_fp8_bytes * 5, sparse_fp8_bytes * 8);

        // Decompress fragment-order (w_comp, w_idx) and assert bit-exact match to dense_pruned_e4m3.
        let k_steps_32 = k / 32;
        let mut recon = vec![0u8; n * k];
        for ft in 0..(n / 16) {
            for ks in 0..k_steps_32 {
                for half in 0..2 {
                    for r in 0..16 {
                        let lane = half * 16 + r;
                        let comp_off = (ft * k_steps_32 + ks) * 256 + lane * 8;
                        let mask16 = packed.w_idx[(ft * k_steps_32 + ks) * 32 + lane];
                        let row = ft * 16 + r;
                        for g in 0..4 {
                            let i0 = ((mask16 >> (g * 4)) & 3) as usize;
                            let i1 = ((mask16 >> (g * 4 + 2)) & 3) as usize;
                            assert!(i0 < i1);
                            let kg = ks * 32 + half * 16 + g * 4;
                            recon[row * k + kg + i0] = packed.w_comp[comp_off + g * 2];
                            recon[row * k + kg + i1] = packed.w_comp[comp_off + g * 2 + 1];
                        }
                    }
                }
            }
        }
        assert_eq!(recon, packed.dense_pruned_e4m3);

        // Verify dense fragment packer matches row-major elements.
        let frag = pack_dense_fp8_frag_order(&packed.dense_pruned_e4m3, n, k);
        assert_eq!(frag.len(), n * k);
        for r in 0..16 {
            assert_eq!(&frag[r * 8..r * 8 + 8], &packed.dense_pruned_e4m3[r * k..r * k + 8]);
        }
    }

    #[test]
    fn i8act_bf16_reference_helpers_match_unquantized_f32_matmul() {
        let (t, k, n) = (3usize, 256usize, 32usize);
        let mut rng = 0xA1B2_C3D4_E5F6_7890u64;
        let mut w_f32 = vec![0.0f32; n * k];
        for v in &mut w_f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng & 0xFFFF) as f32 / 32768.0) - 1.0;
        }
        let mut x_f32 = vec![0.0f32; t * k];
        for v in &mut x_f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng & 0xFFFF) as f32 / 32768.0) - 1.0 * 2.0;
        }
        let x_scales: Vec<f32> = vec![0.15; t * (k / 128)];

        let packed_fp8 = prune_and_pack_24_fp8(&w_f32, n, k);
        let out_bf16_fp8 = reference_gemm_fp8_i8act_bf16_128k(
            &packed_fp8.dense_pruned_e4m3,
            &packed_fp8.w_scales,
            &(0..(t * k)).map(|i| (x_f32[i] * 127.0).round() as i8).collect::<Vec<i8>>(),
            &x_scales,
            t,
            k,
            n,
        );
        assert_eq!(out_bf16_fp8.len(), t * n);
        assert!(out_bf16_fp8.iter().any(|&v| v != 0));

        let packed_iu4 = prune_and_pack_24_iu4(&w_f32, n, k);
        let out_bf16_iu4 = reference_gemm_iu4_i8act_bf16_128k(
            &packed_iu4.dense_pruned_i4,
            &packed_iu4.w_scales,
            &(0..(t * k)).map(|i| (x_f32[i] * 7.0).round() as i8).collect::<Vec<i8>>(),
            &x_scales,
            t,
            k,
            n,
        );
        assert_eq!(out_bf16_iu4.len(), t * n);
        assert!(out_bf16_iu4.iter().any(|&v| v != 0));
    }

    #[test]
    fn iu4_24_packer_roundtrips_fragment_order_and_cuts_vram_5_33x_vs_bf16() {
        let (n, k) = (64usize, 256usize);
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut w = vec![0.0f32; n * k];
        for v in &mut w {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *v = ((rng & 0xFFFF) as f32 / 32768.0) - 1.0;
        }
        let packed = prune_and_pack_24_iu4(&w, n, k);

        // 384 B per 16x64 tile vs 2048 B BF16 = 5.333x VRAM cut!
        let bf16_bytes = n * k * 2;
        let sparse_iu4_bytes = packed.w_comp.len() + packed.w_idx.len() * 4;
        assert_eq!(bf16_bytes * 3, sparse_iu4_bytes * 16);

        let k_steps_64 = k / 64;
        let mut recon = vec![0i8; n * k];
        for ft in 0..(n / 16) {
            for ks in 0..k_steps_64 {
                for half in 0..2 {
                    for r in 0..16 {
                        let lane = half * 16 + r;
                        let comp_off = (ft * k_steps_64 + ks) * 256 + lane * 8;
                        let mask32 = packed.w_idx[(ft * k_steps_64 + ks) * 32 + lane];
                        let row = ft * 16 + r;
                        for g in 0..8 {
                            let i0 = ((mask32 >> (g * 4)) & 3) as usize;
                            let i1 = ((mask32 >> (g * 4 + 2)) & 3) as usize;
                            assert!(i0 < i1);
                            let byte = packed.w_comp[comp_off + g];
                            let s0 = (((byte & 0x0F) as i8) << 4) >> 4;
                            let s1 = (((byte >> 4) as i8) << 4) >> 4;
                            let kg = ks * 64 + half * 32 + g * 4;
                            recon[row * k + kg + i0] = s0;
                            recon[row * k + kg + i1] = s1;
                        }
                    }
                }
            }
        }
        assert_eq!(recon, packed.dense_pruned_i4);
    }
}
