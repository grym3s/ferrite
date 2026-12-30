//! GPU relayout packer for the Wave-5 fused MoE gate_up kernel.
//!
//! `pack_trellis_u4_words` converts canonical `.rad` 4-bit trellis bitstream rows
//! (two codes per byte, low nibble first — the exact byte form
//! `relayout::unpack_trellis_mad_row` consumes) into the little-endian `u32`
//! word layout (8 codes per word, low nibble first) that the shift-register
//! reader inside `ferrite_moe_iqr_gate_up_silu_had_i8` consumes. This cuts the
//! gate_up weight traffic 4x versus the old 16-bit state-word planes.
//!
//! `pack_w4nl64a8h_device` validates alignment and dimensions and sizes the
//! row-major `w4nl64a8h` device planes (`[rows, k_dim/2]` codes plus
//! `[rows, k_dim/64]` E4M3 scales) consumed by `ferrite_moe_w4nl_down_i8`.
//!
//! CPU-only host code; parity with the kernel semantics is proven here against
//! the bit-exact reference decoders in `relayout` / `quant_ref`.

use serde::Serialize;

use crate::quant_ref::{trellis_mad_decode, TRELLIS_MAD_A, TRELLIS_MAD_B};
use crate::rad::{
    RAD_MAX_RANK, RadContainer, RadDtype, RadEncoding, RadFileEntry, RadFilePlane,
    encoding_scheme, plane_role,
};
use crate::relayout::unpack_trellis_mad_row;
use crate::uploader::{WeightsError, WeightPlacement};

/// Number of 4-bit codes packed per `u32` word in the kernel's trellis bitstream.
pub const U4_CODES_PER_WORD: usize = 8;

/// Wave 16 Slice B — the encoding census of the live IQ4R-V4-DFlash2 `.rad`
/// container mapped to its device packing contract (audited 2026-12-16,
/// read-only; see `crates/ferrite-weights/CONTEXT.md`). Every `VramResident` and
/// `CpuMmapOnly` entry in the real container lands in exactly one handled
/// kind — `Unknown` must never appear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum EncodingKind {
    /// `trellis` scheme, `u4` codes, not a w4nl consumer: LE `u32` word repack
    /// (8 codes/word, low nibble first) + trailing planes (per-row f32 scales,
    /// trellis table, MAD constants, `scale.col`) appended verbatim. Consumed
    /// by the fused MoE gate_up shift-register kernels AND — since Wave 24A —
    /// by the exact `ferrite_moe_trellis_u4_gate_up_exact_i8` /
    /// `ferrite_moe_trellis_u4_down_exact_i8` kernels: the live container stores
    /// ALL 20,480 routed experts (gate_up AND down) under this scheme, so the
    /// word repack is byte-identical nibbles + the per-row f32 scale plane.
    TrellisU4,
    /// `trellis` scheme, `u5` codes (GDN `ssm_inz`, QSA `attn_qg`): the
    /// bitstream rides byte-identical (5-bit codes do not fit nibble words)
    /// + trailing planes verbatim.
    TrellisU5,
    /// Literal `w4nl64a8h` / `w4nl` encoding scheme: row-major
    /// `[rows, k/2]` nibble codes + `[rows, k/64]` per-64-K E4M3 scale planes
    /// (`ferrite_moe_w4nl_down_i8`, `ferrite_lm_head_w4_vocab`). Wave 24A removed the
    /// name-pinned `ffn_down_exps` refinement: the live IQ4R-V4 container
    /// carries NO literal w4nl entry (all 10,240 down experts are `trellis`
    /// u4 -> `TrellisU4`), so this kind only fires for containers that store
    /// the scheme name literally.
    W4Nl64A8H,
    /// `affine` scheme, `i8` codes + per-128-K `bf16` group scales: raw
    /// passthrough (dense trunk projections, shared experts, PLE key,
    /// `output.weight`).
    AffineI8Bf16,
    /// `affine` scheme, `fp8_e4m3` codes + per-group `f32` scales (block
    /// 1x128 down / 1x64 up): raw passthrough (Hyper-Connection up/down).
    AffineFp8F32,
    /// `affine` scheme, `fp8_e4m3` codes + one `bf16` scale: raw passthrough
    /// (the `CpuMmapOnly` PLE n-gram table).
    AffineFp8Bf16,
    /// `affine` scheme, `u2` codes + per-128-K `f16` scales + `zero` plane:
    /// raw passthrough (DFlash2 `draft_head`).
    AffineU2F16,
    /// `plain` scheme, single codes plane (`bf16` / `i64` / ...): raw
    /// passthrough (`token_embd.weight`, norms, biases, router).
    Plain,
    /// An encoding the audit does not recognize — must never appear in the
    /// live container (the census test asserts zero).
    Unknown,
}

/// Exact byte layout of one tensor's prepared device placement: where the
/// quantized weight payload and its companion scale table sit inside the VRAM
/// placement, so kernels taking `(codes_ptr, scales_ptr)` never read codes as
/// scales. Offsets are relative to the placement base (the device copy of the
/// staged layout, not the file layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DevicePlaneLayout {
    pub encoding_kind: EncodingKind,
    /// Byte offset of the quantized weight payload (0 for every handled kind:
    /// the codes plane always leads the device layout).
    pub codes_offset: u64,
    /// Byte length of the codes payload in the device layout.
    pub codes_bytes: u64,
    /// Byte offset of the companion scale table, `None` when the entry has no
    /// `scale` plane.
    pub scales_offset: Option<u64>,
    /// Byte length of the companion scale table in the device layout.
    pub scales_bytes: u64,
    /// Total bytes of the prepared device layout — exactly what
    /// `prepare_tensor_for_device` stages for this entry.
    pub device_bytes: u64,
}

/// First plane with the given role: its dtype name + raw plane-table record.
fn first_plane_by_role(
    rad: &RadContainer,
    e: &RadFileEntry,
    enc: &RadEncoding,
    role: &str,
) -> Option<(&'static str, RadFilePlane)> {
    for p in 0..e.n_planes as usize {
        if plane_role(&enc.plane[p]) == role {
            return Some((
                RadDtype::name_from_raw(enc.plane[p].dtype),
                rad.plane_raw(e.plane_first + p as u64),
            ));
        }
    }
    None
}

/// The device-plane layout of one planned entry: encoding kind, exact codes
/// and scale offsets, and the prepared device byte count.
///
/// Raw kinds (`Affine*`, `Plain`) report the file plane geometry — the device
/// copy is byte-identical, so `codes_offset + codes_bytes` and the scale
/// offset are the entry's own plane offsets. Repack kinds report the DEVICE
/// geometry: `TrellisU4` codes become zero-padded LE `u32` words (byte count
/// preserved), `W4Nl64A8H` scales become one E4M3 byte per (row, 64-K group)
/// instead of the file's per-row f32.
///
/// Wave 18 — the trellis repack kinds stage ONLY `[codes][scales]`: the
/// trailing planes (trellis table, `trellis.mad` constants, `scale.col`) are
/// inert payload no gfx1201 kernel reads (the MAD constants are compile-time
/// `FERRITE_TRELLIS_A/B`), so dropping them makes `device_bytes ==
/// codes_bytes + scales_bytes` exactly 256 B aligned on the live container.
/// That equality is the MoE contract: consecutive same-family expert
/// placements then form one contiguous plane whose per-expert stride equals
/// both the kernel's packed-codes stride and its f32/E4M3 scale stride
/// (see `ferrite_wmma_moe_trellis_u4_i8` / `ferrite_wmma_moe_w4nl_down_i8` and their
/// grouped twins).
pub fn compute_plane_offsets(
    rad: &RadContainer,
    placement: &WeightPlacement,
) -> Result<DevicePlaneLayout, WeightsError> {
    let dir_count = rad.header().dir_count as usize;
    if placement.entry_idx >= dir_count {
        return Err(WeightsError::EntryOutOfBounds {
            idx: placement.entry_idx,
            dir_count,
        });
    }
    let e = rad.entry_raw(placement.entry_idx);
    let enc = rad.encoding_raw(e.enc);
    let scheme = encoding_scheme(&enc);

    let (codes_dtype, codes_plane) = first_plane_by_role(rad, &e, &enc, "codes")
        .ok_or_else(|| WeightsError::MissingPlane {
            name: placement.name.clone(),
            role: "codes".to_owned(),
            dtype: "any".to_owned(),
        })?;
    let codes_bytes = codes_plane.bytes;
    let scale_plane = first_plane_by_role(rad, &e, &enc, "scale");
    let scale_dtype = scale_plane.map(|(d, _)| d);

    // Kind derivation — the audited live-container matrix (CONTEXT.md).
    // Wave 24A: the kind follows the container's ACTUAL encoding scheme only.
    // The old name-pinned `ffn_down_exps` -> W4Nl64A8H refinement is gone:
    // all 20,480 live routed experts (gate_up AND down) are `trellis` u4 ->
    // TrellisU4; W4Nl64A8H fires only for a literal `w4nl64a8h`/`w4nl` scheme.
    let kind = match (scheme, codes_dtype, scale_dtype) {
        (_, _, _) if scheme == "trellis" && codes_dtype == "u4" => EncodingKind::TrellisU4,
        (_, _, _) if scheme == "trellis" && codes_dtype == "u5" => EncodingKind::TrellisU5,
        ("w4nl64a8h" | "w4nl", "u4", _) => EncodingKind::W4Nl64A8H,
        ("affine", "i8", Some("bf16")) => EncodingKind::AffineI8Bf16,
        ("affine", "fp8_e4m3", Some("f32")) => EncodingKind::AffineFp8F32,
        ("affine", "fp8_e4m3", Some("bf16")) => EncodingKind::AffineFp8Bf16,
        ("affine", "u2", Some("f16")) => EncodingKind::AffineU2F16,
        ("plain", _, None) => EncodingKind::Plain,
        _ => EncodingKind::Unknown,
    };

    match kind {
        EncodingKind::TrellisU4 => {
            // Device codes = zero-padded LE u32 words over the canonical
            // bitstream (same byte count when codes % 4 == 0, which the live
            // container guarantees: every u4 k_dim is a multiple of 8).
            let words_bytes = codes_bytes.div_ceil(4) * 4;
            let scales_bytes = scale_plane.map(|(_, sp)| sp.bytes).unwrap_or(0);
            Ok(DevicePlaneLayout {
                encoding_kind: kind,
                codes_offset: 0,
                codes_bytes,
                scales_offset: Some(words_bytes),
                scales_bytes,
                device_bytes: words_bytes + scales_bytes,
            })
        }
        EncodingKind::TrellisU5 => {
            let scales_bytes = scale_plane.map(|(_, sp)| sp.bytes).unwrap_or(0);
            Ok(DevicePlaneLayout {
                encoding_kind: kind,
                codes_offset: 0,
                codes_bytes,
                scales_offset: Some(codes_bytes),
                scales_bytes,
                device_bytes: codes_bytes + scales_bytes,
            })
        }
        EncodingKind::W4Nl64A8H => {
            // Device scales = one E4M3 byte per (row, 64-K group), converted
            // from the file's per-row f32 plane (the live down experts).
            let rank = (e.rank as usize).min(RAD_MAX_RANK);
            let shape = &e.shape[..rank];
            let (rows, k_dim) = if rank >= 2 {
                (shape[0] as u64, shape[1] as u64)
            } else if rank == 1 {
                (1u64, shape[0] as u64)
            } else {
                return Err(WeightsError::Shape("w4nl entry has rank 0"));
            };
            if k_dim == 0 || k_dim % 64 != 0 {
                return Err(WeightsError::Shape("w4nl k_dim must be a positive multiple of 64"));
            }
            let scales_bytes = rows * k_dim / 64;
            Ok(DevicePlaneLayout {
                encoding_kind: kind,
                codes_offset: 0,
                codes_bytes,
                scales_offset: Some(codes_bytes),
                scales_bytes,
                device_bytes: codes_bytes + scales_bytes,
            })
        }
        // Raw kinds: the device copy is byte-identical to the entry span.
        _ => {
            let scales = scale_plane.map(|(_, sp)| (sp.offset - e.offset, sp.bytes));
            Ok(DevicePlaneLayout {
                encoding_kind: kind,
                codes_offset: codes_plane.offset - e.offset,
                codes_bytes,
                scales_offset: scales.map(|(off, _)| off),
                scales_bytes: scales.map(|(_, b)| b).unwrap_or(0),
                device_bytes: e.bytes,
            })
        }
    }
}

/// Pack canonical `.rad` 4-bit trellis bitstream bytes into little-endian `u32`
/// words (8 codes per word, low nibble first), matching the kernel's
/// shift-register reader.
///
/// Each input byte holds two codes (low nibble = first code), so a word is
/// exactly the little-endian `u32` of 4 consecutive bytes; code `i` of the row
/// lands in nibble `i % 8` of word `i / 8`. Call this per row (or over a
/// concatenation of rows whose `k_dim` is a multiple of 8, so words never
/// straddle rows). A trailing partial word is zero-padded (the kernel requires
/// `k_dim % 8 == 0`, so padding only matters for oracle/inspection use).
/// Appends to `out_u32`.
pub fn pack_trellis_u4_words(codes_packed_bytes: &[u8], out_u32: &mut Vec<u32>) {
    for chunk in codes_packed_bytes.chunks(4) {
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        out_u32.push(u32::from_le_bytes(buf));
    }
}

/// Decode `x_i8 . w_row` two ways and assert bit-exact agreement, proving the
/// packed-word shift-register reader matches `relayout::unpack_trellis_mad_row`:
///
/// 1. Kernel path: feed the packed `u32` words' nibbles (low first) into a
///    16-bit shift register seeded with the row's last 3 codes (tail-biting
///    warm-up, identical to the kernel), and decode with
///    `trellis_mad_decode` (the CPU twin of `ferrite_trellis_mad_q`) after each feed.
/// 2. Reference path: `unpack_trellis_mad_row` with `row_scale = 1.0`.
///
/// Asserts every per-element quantized value agrees, then returns the exact
/// integer dot product `sum_k x[k] * q_k`. `words` must be the output of
/// `pack_trellis_u4_words(codes_packed_bytes, _)`.
pub fn cpu_verify_packed_trellis_dot(
    codes_packed_bytes: &[u8],
    words: &[u32],
    x_i8: &[i8],
    k_dim: usize,
) -> i64 {
    assert!(
        k_dim >= 4 && k_dim % U4_CODES_PER_WORD == 0,
        "cpu_verify_packed_trellis_dot: k_dim={k_dim} must be a multiple of {U4_CODES_PER_WORD} (>= 4)"
    );
    assert_eq!(
        words.len(),
        k_dim / U4_CODES_PER_WORD,
        "cpu_verify_packed_trellis_dot: word count {} != {}/{}",
        words.len(),
        k_dim / U4_CODES_PER_WORD,
        U4_CODES_PER_WORD
    );
    assert_eq!(
        x_i8.len(),
        k_dim,
        "cpu_verify_packed_trellis_dot: x_i8 len {} != k_dim {k_dim}",
        x_i8.len()
    );

    // Reference path: row_scale 1.0 -> out[i] == q(state_i) exactly.
    let mut ref_q = vec![0.0f32; k_dim];
    unpack_trellis_mad_row(
        codes_packed_bytes,
        4,
        1.0,
        k_dim,
        TRELLIS_MAD_A,
        TRELLIS_MAD_B,
        &mut ref_q,
    );

    // Kernel path: forward walk with per-128-code-block re-seeding, bit-identical
    // to the kernel. Block b (codes e = 128b .. e+127) seeds its registers from
    // the word BEFORE the block: (P >> 16) & 0xFFF0 = [0, c_{e-3}, c_{e-2},
    // c_{e-1}], so feeding code e completes state_{e-3} (tail-biting, mod k_dim;
    // block 0 seeds from the row's last word). Feeding code i forward then leaves
    // st = state_{i-3}, so each decode pairs with the activation x[(i-3) mod
    // k_dim], exactly like the kernel's offset read.
    assert!(
        !words.is_empty() && words.len() % 16 == 0,
        "cpu_verify_packed_trellis_dot: word count {} must be a positive multiple of 16 (128-code blocks)",
        words.len()
    );
    let mut st = 0u32;
    let mut dot = 0i64;
    for (w_idx, &word) in words.iter().enumerate() {
        if w_idx % 16 == 0 {
            let prev = if w_idx == 0 { words.len() - 1 } else { w_idx - 1 };
            st = (words[prev] >> 16) & 0xFFF0;
        }
        for n in 0..U4_CODES_PER_WORD {
            let i = w_idx * U4_CODES_PER_WORD + n;
            if i >= k_dim {
                continue; // zero-padded tail nibbles carry no code
            }
            let code4 = (word >> (n * 4)) & 0xF;
            st = ((st >> 4) | (code4 << 12)) & 0xFFFF;
            let j = if i >= 3 { i - 3 } else { i + k_dim - 3 };
            let q = trellis_mad_decode(st as u16, TRELLIS_MAD_A, TRELLIS_MAD_B);
            assert_eq!(
                q as f32,
                ref_q[j],
                "code {i}: kernel-path q {q} != unpack_trellis_mad_row state_{j} {}",
                ref_q[j]
            );
            dot += i64::from(x_i8[j]) * i64::from(q);
        }
    }
    dot
}

/// Device-plane descriptor for `ferrite_moe_w4nl_down_i8`: row-major
/// `[rows, k_dim/2]` packed u4 codes plus `[rows, k_dim/64]` E4M3 scales.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedW4Nl64A8H {
    /// Row-major packed 4-bit codes, two per byte, low nibble first.
    pub codes_packed: Vec<u8>,
    /// Row-major per-64-K E4M3FN scales, one per 64-element K group.
    pub scales_e4m3: Vec<u8>,
    /// Number of weight rows (e.g. `n_exp * hidden_dim`).
    pub rows: usize,
    /// K dimension of each row (the MoE `inter_dim`).
    pub k_dim: usize,
    /// Byte length of one row's code plane (`k_dim / 2`).
    pub codes_row_bytes: usize,
    /// Byte length of one row's scale plane (`k_dim / 64`).
    pub scales_row_bytes: usize,
}

/// Validate alignment and dimensions for `ferrite_moe_w4nl_down_i8` and return the
/// row-major device-plane descriptor. Requires `k_dim % 64 == 0` (E4M3 scale
/// groups) and `k_dim / 2 % 4 == 0` (4-byte code-row alignment, the kernel's
/// `inter_dim / 2` stride is 4-byte aligned); `codes_packed.len()` must equal
/// `rows * k_dim / 2` and `scales_e4m3.len()` must equal `rows * k_dim / 64`.
pub fn pack_w4nl64a8h_device(
    codes_packed: &[u8],
    scales_e4m3: &[u8],
    rows: usize,
    k_dim: usize,
) -> PackedW4Nl64A8H {
    assert!(
        k_dim >= 64 && k_dim % 64 == 0,
        "pack_w4nl64a8h_device: k_dim={k_dim} must be a positive multiple of 64"
    );
    let codes_row_bytes = k_dim / 2;
    let scales_row_bytes = k_dim / 64;
    assert!(
        codes_row_bytes % 4 == 0,
        "pack_w4nl64a8h_device: code row stride {codes_row_bytes} B is not 4-byte aligned"
    );
    assert_eq!(
        codes_packed.len(),
        rows * codes_row_bytes,
        "pack_w4nl64a8h_device: codes_packed len {} != rows*k_dim/2 = {}",
        codes_packed.len(),
        rows * codes_row_bytes
    );
    assert_eq!(
        scales_e4m3.len(),
        rows * scales_row_bytes,
        "pack_w4nl64a8h_device: scales_e4m3 len {} != rows*k_dim/64 = {}",
        scales_e4m3.len(),
        rows * scales_row_bytes
    );
    PackedW4Nl64A8H {
        codes_packed: codes_packed.to_vec(),
        scales_e4m3: scales_e4m3.to_vec(),
        rows,
        k_dim,
        codes_row_bytes,
        scales_row_bytes,
    }
}

/// Device twin of `ferrite_w4nl_code_to_f32` (`ferrite_common.h`): the 16-entry
/// symmetric codebook decode without the group scale, used to prove the
/// packed-plane row decode agrees with the kernel's decode path.
fn w4nl_code_to_f32_device(code4: u32) -> f32 {
    let sign_bit = (code4 >> 3) & 1;
    let mag = if sign_bit != 0 { code4 & 7 } else { 7 - (code4 & 7) };
    let abs_v: f32 = match mag {
        0 => 1.125,
        1 => 3.25,
        2 => 5.5,
        3 => 8.0,
        4 => 11.0,
        5 => 14.0,
        6 => 18.0,
        _ => 22.0,
    };
    if sign_bit != 0 {
        abs_v
    } else {
        -abs_v
    }
}

/// Decode one row of a `PackedW4Nl64A8H` plane exactly the way
/// `ferrite_moe_w4nl_down_i8` does: low nibble = even k, high nibble = odd k,
/// codebook value times the row's E4M3 group scale times `2^-13`.
pub fn w4nl64a8h_device_row(plane: &PackedW4Nl64A8H, row: usize, out: &mut [f32]) {
    assert!(row < plane.rows, "w4nl64a8h_device_row: row {row} >= {}", plane.rows);
    assert!(out.len() >= plane.k_dim, "w4nl64a8h_device_row: out too small");
    let codes = &plane.codes_packed[row * plane.codes_row_bytes..(row + 1) * plane.codes_row_bytes];
    let scales = &plane.scales_e4m3[row * plane.scales_row_bytes..(row + 1) * plane.scales_row_bytes];
    for k in 0..plane.k_dim {
        let byte = codes[k / 2];
        let code4 = if k % 2 == 0 { u32::from(byte & 0x0F) } else { u32::from(byte >> 4) };
        let scale = crate::relayout::decode_e4m3_to_f32(scales[k / 64]);
        out[k] = w4nl_code_to_f32_device(code4) * scale * crate::quant_ref::W4NL_GLOBAL_SCALE;
    }
}

/// Bit-exact CPU twin of `ferrite_w65_repack_trellis_u4_unit`: converts
/// `[out_dim, k_dim / 2]` row-major u4 codes into the 1024-byte unit-tiled
/// layout `[out_dim / 16, k_dim / 128, 32, 8]` (32 lanes × 8 LE u32 words).
pub fn repack_trellis_u4_unit_cpu(
    src_codes: &[u8],
    out_dim: usize,
    k_dim: usize,
    dst_units: &mut [u8],
) {
    debug_assert!(out_dim % 16 == 0 && k_dim % 128 == 0);
    let row_bytes = k_dim >> 1;
    let total_bytes = out_dim * row_bytes;
    assert_eq!(src_codes.len(), total_bytes);
    assert_eq!(dst_units.len(), total_bytes);
    let n_rt = out_dim >> 4;
    let nkb = k_dim >> 7;
    for rt in 0..n_rt {
        let src_base = (rt * 16) * row_bytes;
        for kb in 0..nkb {
            let unit_idx = rt * nkb + kb;
            let dst_unit = &mut dst_units[unit_idx * 1024..(unit_idx + 1) * 1024];
            let col_kb = kb * 64;
            for lane in 0..32usize {
                let col_off = col_kb + lane * 2;
                let (mut d0, mut d1, mut d2, mut d3) = (0u32, 0u32, 0u32, 0u32);
                let (mut d4, mut d5, mut d6, mut d7) = (0u32, 0u32, 0u32, 0u32);
                for q in 0..8usize {
                    let off = src_base + (15 - q) * row_bytes + col_off;
                    let w = u16::from_le_bytes([src_codes[off], src_codes[off + 1]]) as u32;
                    let sh = (q * 4) as u32;
                    d0 |= (w & 0xF) << sh;
                    d2 |= ((w >> 4) & 0xF) << sh;
                    d4 |= ((w >> 8) & 0xF) << sh;
                    d6 |= ((w >> 12) & 0xF) << sh;
                }
                for q in 0..8usize {
                    let off = src_base + (7 - q) * row_bytes + col_off;
                    let w = u16::from_le_bytes([src_codes[off], src_codes[off + 1]]) as u32;
                    let sh = (q * 4) as u32;
                    d1 |= (w & 0xF) << sh;
                    d3 |= ((w >> 4) & 0xF) << sh;
                    d5 |= ((w >> 8) & 0xF) << sh;
                    d7 |= ((w >> 12) & 0xF) << sh;
                }
                let o = lane * 32;
                dst_unit[o..o + 4].copy_from_slice(&d0.to_le_bytes());
                dst_unit[o + 4..o + 8].copy_from_slice(&d1.to_le_bytes());
                dst_unit[o + 8..o + 12].copy_from_slice(&d2.to_le_bytes());
                dst_unit[o + 12..o + 16].copy_from_slice(&d3.to_le_bytes());
                dst_unit[o + 16..o + 20].copy_from_slice(&d4.to_le_bytes());
                dst_unit[o + 20..o + 24].copy_from_slice(&d5.to_le_bytes());
                dst_unit[o + 24..o + 28].copy_from_slice(&d6.to_le_bytes());
                dst_unit[o + 28..o + 32].copy_from_slice(&d7.to_le_bytes());
            }
        }
    }
}

/// Bit-exact CPU twin of `ferrite_w66_repack_trellis_u5_unit`: converts
/// `[out_dim, k_dim * 5 / 8]` row-major u5 codes into the 1280-byte unit-tiled
/// layout `[out_dim / 16, k_dim / 128, 32, 10]` (32 lanes × 10 LE u32 words).
pub fn repack_trellis_u5_unit_cpu(
    src_codes: &[u8],
    out_dim: usize,
    k_dim: usize,
    dst_units: &mut [u8],
) {
    debug_assert!(out_dim % 16 == 0 && k_dim % 128 == 0);
    let row_bytes = (k_dim * 5) / 8;
    let total_bytes = out_dim * row_bytes;
    assert_eq!(src_codes.len(), total_bytes);
    assert_eq!(dst_units.len(), total_bytes);
    let n_rt = out_dim >> 4;
    let nkb = k_dim >> 7;
    for rt in 0..n_rt {
        let src_base = (rt * 16) * row_bytes;
        for kb in 0..nkb {
            let unit_idx = rt * nkb + kb;
            let dst_unit = &mut dst_units[unit_idx * 1280..(unit_idx + 1) * 1280];
            for lane in 0..32usize {
                let bit0 = lane * 20;
                let col_byte_off = kb * 80 + ((bit0 >> 5) << 2);
                let sh = (bit0 & 31) as u32;
                let (mut c0_lo, mut c1_lo, mut c2_lo, mut c3_lo) = (0u64, 0u64, 0u64, 0u64);
                let (mut c0_hi, mut c1_hi, mut c2_hi, mut c3_hi) = (0u32, 0u32, 0u32, 0u32);
                for q in 0..16usize {
                    let r = 15 - q;
                    let off = src_base + r * row_bytes + col_byte_off;
                    let w_lo = u32::from_le_bytes([
                        src_codes[off],
                        src_codes[off + 1],
                        src_codes[off + 2],
                        src_codes[off + 3],
                    ]);
                    let w20 = if sh <= 12 {
                        w_lo >> sh
                    } else {
                        let w_hi = u32::from_le_bytes([
                            src_codes[off + 4],
                            src_codes[off + 5],
                            src_codes[off + 6],
                            src_codes[off + 7],
                        ]);
                        ((((w_hi as u64) << 32) | (w_lo as u64)) >> sh) as u32
                    };
                    let v0 = w20 & 31;
                    let v1 = (w20 >> 5) & 31;
                    let v2 = (w20 >> 10) & 31;
                    let v3 = (w20 >> 15) & 31;
                    if q < 12 {
                        let b = (q * 5) as u32;
                        c0_lo |= (v0 as u64) << b;
                        c1_lo |= (v1 as u64) << b;
                        c2_lo |= (v2 as u64) << b;
                        c3_lo |= (v3 as u64) << b;
                    } else if q == 12 {
                        c0_lo |= (v0 as u64) << 60;
                        c0_hi |= v0 >> 4;
                        c1_lo |= (v1 as u64) << 60;
                        c1_hi |= v1 >> 4;
                        c2_lo |= (v2 as u64) << 60;
                        c2_hi |= v2 >> 4;
                        c3_lo |= (v3 as u64) << 60;
                        c3_hi |= v3 >> 4;
                    } else {
                        let b = (q * 5 - 64) as u32;
                        c0_hi |= v0 << b;
                        c1_hi |= v1 << b;
                        c2_hi |= v2 << b;
                        c3_hi |= v3 << b;
                    }
                }
                let d0 = c0_lo as u32;
                let d1 = (c0_lo >> 32) as u32;
                let d2 = c0_hi | ((c1_lo as u32) << 16);
                let d3 = (c1_lo >> 16) as u32;
                let d4 = ((c1_lo >> 48) as u32) | (c1_hi << 16);
                let d5 = c2_lo as u32;
                let d6 = (c2_lo >> 32) as u32;
                let d7 = c2_hi | ((c3_lo as u32) << 16);
                let d8 = (c3_lo >> 16) as u32;
                let d9 = ((c3_lo >> 48) as u32) | (c3_hi << 16);
                let o = lane * 40;
                dst_unit[o..o + 4].copy_from_slice(&d0.to_le_bytes());
                dst_unit[o + 4..o + 8].copy_from_slice(&d1.to_le_bytes());
                dst_unit[o + 8..o + 12].copy_from_slice(&d2.to_le_bytes());
                dst_unit[o + 12..o + 16].copy_from_slice(&d3.to_le_bytes());
                dst_unit[o + 16..o + 20].copy_from_slice(&d4.to_le_bytes());
                dst_unit[o + 20..o + 24].copy_from_slice(&d5.to_le_bytes());
                dst_unit[o + 24..o + 28].copy_from_slice(&d6.to_le_bytes());
                dst_unit[o + 28..o + 32].copy_from_slice(&d7.to_le_bytes());
                dst_unit[o + 32..o + 36].copy_from_slice(&d8.to_le_bytes());
                dst_unit[o + 36..o + 40].copy_from_slice(&d9.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_ref::{w4nl_decode_code, W4NL_GLOBAL_SCALE};
    use crate::rad::MappingTier;
    use crate::relayout::unpack_w4nl64a8h_row;
    use crate::uploader::WeightPlacement;

    /// Build a `VramResident` placement for `name` from a container.
    fn placement_of(rad: &RadContainer, name: &str) -> WeightPlacement {
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .unwrap_or_else(|| panic!("entry {name} present"));
        let e = rad.entry_raw(idx);
        WeightPlacement {
            entry_idx: idx,
            name: name.to_owned(),
            layer: e.layer,
            expert: e.expert,
            tier: MappingTier::VramResident,
            file_offset: e.offset,
            bytes: e.bytes,
            vram_offset: Some(0),
        }
    }

    // ------------------------------------------------------------------
    // Wave 16 Slice B — DevicePlaneLayout on the real .rad container
    // ------------------------------------------------------------------

    /// Every pinned entry of the live IQ4R-V4-DFlash2 container gets its
    /// exact audited device-plane byte math (audited 2026-12-16, read-only).
    #[test]
    fn compute_plane_offsets_matches_the_audited_live_rad_geometry() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        let rad = RadContainer::open(&live_rad).expect("open live .rad");

        // (name, kind, codes_bytes, scales_offset, scales_bytes, device_bytes)
        let pinned: &[(&str, EncodingKind, u64, Option<u64>, u64, u64)] = &[
            // Routed gate_up expert: trellis u4 -> LE u32 words + E4M3-free
            // f32 row scales; Wave 18 drops the inert trailing planes, so
            // device_bytes == codes + scales exactly (the MoE stride contract).
            ("blk.0.ffn_gate_up_exps.0.weight", EncodingKind::TrellisU4,
             1_048_576, Some(1_048_576), 4_096, 1_052_672),
            // Routed down expert: Wave 24A — the live container stores it as
            // trellis u4 like gate_up, so it stages as TrellisU4: byte-identical
            // nibble codes + the per-row f32 scale plane verbatim (2048 * 4 B).
            ("blk.0.ffn_down_exps.0.weight", EncodingKind::TrellisU4,
             524_288, Some(524_288), 8_192, 532_480),
            // Hyper-Connection down/up: fp8_e4m3 codes + f32 group scales.
            ("blk.0.attn_hc_down.weight", EncodingKind::AffineFp8F32,
             2_097_152, Some(2_097_152), 65_536, 2_162_688),
            ("blk.0.attn_hc_up.weight", EncodingKind::AffineFp8F32,
             2_097_152, Some(2_097_152), 131_072, 2_228_224),
            ("output_hc_down.weight", EncodingKind::AffineFp8F32,
             2_097_152, Some(2_097_152), 65_536, 2_162_688),
            ("output_hc_up.weight", EncodingKind::AffineFp8F32,
             2_097_152, Some(2_097_152), 131_072, 2_228_224),
            // Shared experts: affine i8 + per-128-K bf16 scales.
            ("blk.0.ffn_gate_up_shexp.weight", EncodingKind::AffineI8Bf16,
             2_097_152, Some(2_097_152), 32_768, 2_129_920),
            ("blk.0.ffn_down_shexp.weight", EncodingKind::AffineI8Bf16,
             1_048_576, Some(1_048_576), 16_384, 1_064_960),
            // PLE key plane + the CpuMmapOnly PLE n-gram table.
            ("blk.1.ple_key.weight", EncodingKind::AffineI8Bf16,
             16_777_216, Some(16_777_216), 262_144, 17_039_360),
            ("blk.1.ple_ngram.weight", EncodingKind::AffineFp8Bf16,
             20_480_458_752, Some(20_480_458_752), 2, 20_480_458_754),
            // LM head / output weight.
            ("output.weight", EncodingKind::AffineI8Bf16,
             508_559_360, Some(508_559_360), 7_946_240, 516_505_600),
            // DFlash2 draft head: u2 codes + f16 scales + zero plane.
            ("dflash.draft_head.weight", EncodingKind::AffineU2F16,
             127_139_840, Some(127_139_840), 7_946_240, 139_059_200),
            // Plain single-plane entries: no scale plane.
            ("token_embd.weight", EncodingKind::Plain,
             1_017_118_720, None, 0, 1_017_118_720),
            ("blk.0.attn_hc_norm.weight", EncodingKind::Plain,
             16_384, None, 0, 16_384),
            ("blk.0.ssm_conv1d.weight", EncodingKind::Plain,
             65_536, None, 0, 65_536),
        ];
        let assert_geometry =
            |name: &str,
             kind: EncodingKind,
             codes_bytes: u64,
             scales_offset: Option<u64>,
             scales_bytes: u64,
             device_bytes: u64| {
                let p = placement_of(&rad, name);
                let l = compute_plane_offsets(&rad, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(l.encoding_kind, kind, "{name} kind");
                assert_eq!(l.codes_offset, 0, "{name} codes_offset (codes plane always leads)");
                assert_eq!(l.codes_bytes, codes_bytes, "{name} codes_bytes");
                assert_eq!(l.scales_offset, scales_offset, "{name} scales_offset");
                assert_eq!(l.scales_bytes, scales_bytes, "{name} scales_bytes");
                assert_eq!(l.device_bytes, device_bytes, "{name} device_bytes");
                // The layout never overlaps: device_bytes >= codes + scales, and
                // for the contiguous raw kinds the planes fill the entry exactly.
                assert!(l.device_bytes >= l.codes_bytes + l.scales_bytes, "{name} overlap");
                match kind {
                    EncodingKind::Plain
                    | EncodingKind::AffineI8Bf16
                    | EncodingKind::AffineFp8F32
                    | EncodingKind::AffineFp8Bf16 => {
                        assert_eq!(
                            l.device_bytes,
                            l.codes_bytes + l.scales_bytes,
                            "{name} raw contiguous"
                        );
                    }
                    _ => {}
                }
            };
        for &(name, kind, codes_bytes, scales_offset, scales_bytes, device_bytes) in pinned {
            assert_geometry(name, kind, codes_bytes, scales_offset, scales_bytes, device_bytes);
        }
        // Dense trunk projections may be either TrellisU5 (legacy) or
        // AffineI8Bf16 (i8-trunk containers); check exact geometry for the
        // encoding present.
        let trunk_variants: &[(&str, (u64, u64, u64), (u64, u64, u64))] = &[
            (
                "blk.0.ssm_inz.weight",
                (15_728_640, 49_152, 15_777_792),
                (25_165_824, 393_216, 25_559_040),
            ),
            (
                "blk.3.attn_qg.weight",
                (10_485_760, 32_768, 10_518_528),
                (16_777_216, 262_144, 17_039_360),
            ),
        ];
        for &(name, u5_geom, i8_geom) in trunk_variants {
            let p = placement_of(&rad, name);
            let l = compute_plane_offsets(&rad, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
            match l.encoding_kind {
                EncodingKind::TrellisU5 => {
                    let (cb, sb, db) = u5_geom;
                    assert_geometry(name, EncodingKind::TrellisU5, cb, Some(cb), sb, db);
                }
                EncodingKind::AffineI8Bf16 => {
                    let (cb, sb, db) = i8_geom;
                    assert_geometry(name, EncodingKind::AffineI8Bf16, cb, Some(cb), sb, db);
                }
                other => panic!("{name}: expected TrellisU5 or AffineI8Bf16, got {other:?}"),
            }
        }
        // The DFlash2 draft head carries a trailing `zero` plane: the one raw
        // kind whose codes + scales do NOT fill the entry span.
        let p = placement_of(&rad, "dflash.draft_head.weight");
        let l = compute_plane_offsets(&rad, &p).unwrap();
        assert_eq!(l.device_bytes - l.codes_bytes - l.scales_bytes, 3_973_120, "zero plane bytes");
    }

    /// The full live-container census: every directory entry maps to a handled
    /// `EncodingKind` (0 `Unknown`), with the exact audited per-kind counts.
    #[test]
    fn compute_plane_offsets_live_census_has_zero_unknown() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let dir_count = rad.header().dir_count as usize;
        assert_eq!(dir_count, 21_685, "live container directory census");
        let mut counts = std::collections::BTreeMap::<EncodingKind, usize>::new();
        for i in 0..dir_count {
            let e = rad.entry_raw(i);
            let name = rad.get_str(e.name).to_owned();
            let p = WeightPlacement {
                entry_idx: i,
                name,
                layer: e.layer,
                expert: e.expert,
                tier: MappingTier::VramResident,
                file_offset: e.offset,
                bytes: e.bytes,
                vram_offset: Some(0),
            };
            let l = compute_plane_offsets(&rad, &p).expect("layout for every entry");
            *counts.entry(l.encoding_kind).or_insert(0) += 1;
        }
        assert_eq!(
            counts.get(&EncodingKind::Unknown).copied().unwrap_or(0),
            0,
            "unknown encodings: {counts:?}"
        );
        assert_eq!(counts.get(&EncodingKind::TrellisU4).copied().unwrap_or(0), 20_480);
        // Wave 24A: the live container carries no literal w4nl scheme — the
        // 10,240 down experts are trellis u4 and count under TrellisU4 above.
        assert_eq!(counts.get(&EncodingKind::W4Nl64A8H).copied().unwrap_or(0), 0);
        let trellis_u5_count = counts.get(&EncodingKind::TrellisU5).copied().unwrap_or(0);
        assert!(
            trellis_u5_count == 40 || trellis_u5_count == 0,
            "expected 40 TrellisU5 (legacy trunk) or 0 (AffineI8Bf16 trunk), got {trellis_u5_count}"
        );
        let expected_affine_i8 = if trellis_u5_count == 0 { 174 + 40 } else { 174 };
        assert_eq!(
            counts.get(&EncodingKind::AffineI8Bf16).copied().unwrap_or(0),
            expected_affine_i8
        );
        assert_eq!(counts.get(&EncodingKind::AffineFp8F32).copied().unwrap_or(0), 162);
        assert_eq!(counts.get(&EncodingKind::AffineFp8Bf16).copied().unwrap_or(0), 1);
        assert_eq!(counts.get(&EncodingKind::AffineU2F16).copied().unwrap_or(0), 1);
        assert_eq!(counts.get(&EncodingKind::Plain).copied().unwrap_or(0), 827);
        let total: usize = counts.values().sum();
        assert_eq!(total, dir_count, "census covers every entry");
        for (k, n) in &counts {
            eprintln!("census {k:?}: {n}");
        }
    }

    /// Synthetic-container unit coverage: the layout must agree with the
    /// staging path's byte math for a repack entry, a w4nl entry and a raw one.
    #[test]
    fn compute_plane_offsets_synthetic_repack_expansion() {
        let (rad, path) = crate::uploader::tests::synth_container_for_relayout();
        let p = crate::uploader::tests::synth_placement(&rad, "blk.0.ffn_gate_up_exps.0.weight");
        let l = compute_plane_offsets(&rad, &p).expect("trellis layout");
        assert_eq!(l.encoding_kind, EncodingKind::TrellisU4);
        // codes 16 B -> 16 B of LE u32 words, scale 4 B; Wave 18 drops the
        // 8 B trellis.mad trailing plane (inert payload, no kernel reader).
        assert_eq!(
            (l.codes_bytes, l.scales_offset, l.scales_bytes, l.device_bytes),
            (16u64, Some(16u64), 4u64, 20u64),
            "trellis-u4 device expansion"
        );
        // Wave 24A: the synthetic down expert carries the live container's
        // shape — `trellis` u4 codes + a per-row f32 scale plane — and must
        // classify as TrellisU4: codes repack byte-identical (64 B is a
        // multiple of 4), the f32 scales ride verbatim (2 rows * 4 B), and
        // the trailing planes are dropped.
        let p2 = crate::uploader::tests::synth_placement(&rad, "blk.0.ffn_down_exps.0.weight");
        let l2 = compute_plane_offsets(&rad, &p2).expect("trellis down layout");
        assert_eq!(l2.encoding_kind, EncodingKind::TrellisU4);
        assert_eq!(
            (l2.codes_bytes, l2.scales_offset, l2.scales_bytes, l2.device_bytes),
            (64u64, Some(64u64), 8u64, 72u64),
            "trellis-u4 down-expert device expansion"
        );
        // A literal `w4nl64a8h` scheme still classifies as W4Nl64A8H:
        // codes 64 B + 2 rows * 1 E4M3 byte per 64-K group.
        let p4 = crate::uploader::tests::synth_placement(&rad, "synth.w4nl.weight");
        let l4 = compute_plane_offsets(&rad, &p4).expect("w4nl layout");
        assert_eq!(l4.encoding_kind, EncodingKind::W4Nl64A8H);
        assert_eq!(
            (l4.codes_bytes, l4.scales_offset, l4.scales_bytes, l4.device_bytes),
            (64u64, Some(64u64), 2u64, 66u64),
            "w4nl device expansion"
        );
        let p3 = crate::uploader::tests::synth_placement(&rad, "synth.plain.weight");
        let l3 = compute_plane_offsets(&rad, &p3).expect("plain layout");
        assert_eq!(l3.encoding_kind, EncodingKind::Plain);
        assert_eq!(
            (l3.codes_bytes, l3.scales_offset, l3.device_bytes),
            (64u64, None, 64u64)
        );
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    /// Deterministic 4-bit code stream: code i = (i * 7 + 3) & 0xF, packed
    /// two per byte, low nibble first (canonical `.rad` trellis bitstream form).
    fn synthetic_row_bytes(k_dim: usize) -> Vec<u8> {
        (0..k_dim)
            .map(|i| ((i * 7 + 3) & 0xF) as u8)
            .collect::<Vec<u8>>()
            .chunks(2)
            .map(|c| match c {
                [lo] => *lo,
                [lo, hi] => lo | (hi << 4),
                _ => unreachable!(),
            })
            .collect()
    }

    /// Panic message silencer for the negative-path tests.
    fn panics<R>(f: impl FnOnce() -> R + std::panic::UnwindSafe) -> bool {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(f);
        std::panic::set_hook(prev);
        result.is_err()
    }

    #[test]
    fn pack_trellis_u4_words_is_little_endian_u32_of_four_bytes() {
        let bytes = [0x21u8, 0x65, 0xAB, 0x0F];
        let mut out = Vec::new();
        pack_trellis_u4_words(&bytes, &mut out);
        assert_eq!(out, vec![u32::from_le_bytes(bytes)]);
        // Appends, does not truncate.
        let mut out2 = vec![0xDEAD_BEEFu32];
        pack_trellis_u4_words(&bytes, &mut out2);
        assert_eq!(out2, vec![0xDEAD_BEEFu32, u32::from_le_bytes(bytes)]);
    }

    #[test]
    fn pack_trellis_u4_words_zero_pads_partial_tail_word() {
        // 12 codes = 6 bytes -> word 0 full, word 1 holds codes 8..11 + zero padding.
        let bytes: Vec<u8> = (0..6u8).map(|i| (i | (i << 4)) as u8).collect(); // 6 bytes = 12 codes
        let mut out = Vec::new();
        pack_trellis_u4_words(&bytes, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        let expected_w1 = u32::from(bytes[4]) | (u32::from(bytes[5]) << 8);
        assert_eq!(out[1], expected_w1);
        assert_eq!(out[1] >> 16, 0); // nibbles 4..7 of the tail word are zero-padded
    }

    #[test]
    fn shift_register_decode_matches_unpack_trellis_mad_row() {
        // Real-shape row: k_dim = 2048 (256 words). Verify per-element q parity
        // AND the exact integer dot product against a reference x vector.
        let k_dim = 2048usize;
        let codes = synthetic_row_bytes(k_dim);
        let mut words = Vec::new();
        pack_trellis_u4_words(&codes, &mut words);
        assert_eq!(words.len(), k_dim / 8);

        let x: Vec<i8> = (0..k_dim)
            .map(|i| (((i * 37 + 11) % 256) as i16 - 128) as i8)
            .collect();
        let dot = cpu_verify_packed_trellis_dot(&codes, &words, &x, k_dim);

        // Independent reference dot: unpack_trellis_mad_row (row_scale 1.0) per element.
        let mut ref_q = vec![0.0f32; k_dim];
        unpack_trellis_mad_row(&codes, 4, 1.0, k_dim, TRELLIS_MAD_A, TRELLIS_MAD_B, &mut ref_q);
        let ref_dot: i64 = ref_q
            .iter()
            .zip(x.iter())
            .map(|(&q, &xi)| i64::from(xi) * (q as i64))
            .sum();
        assert_eq!(dot, ref_dot);

        // Tail-biting sanity: the first decoded state must use the row's LAST
        // 3 codes. Rebuild state 0 by hand from the canonical bitstream.
        let full: Vec<u8> = codes.clone();
        let total_bits = k_dim * 4;
        let mut state0 = 0u32;
        for j in 0..16 {
            let b = j % total_bits; // window of code 0 wraps: bits 0..15, no wrap at j<16
            state0 |= u32::from((full[b / 8] >> (b % 8)) & 1) << j;
        }
        assert_eq!(
            trellis_mad_decode(state0 as u16, TRELLIS_MAD_A, TRELLIS_MAD_B),
            ref_q[0] as i32
        );
        // And a wrapped state (code k_dim-1 reads codes k_dim-1, 0, 1, 2).
        let mut state_last = 0u32;
        for j in 0..16 {
            let b = ((k_dim - 1) * 4 + j) % total_bits;
            state_last |= u32::from((full[b / 8] >> (b % 8)) & 1) << j;
        }
        assert_eq!(
            trellis_mad_decode(state_last as u16, TRELLIS_MAD_A, TRELLIS_MAD_B),
            ref_q[k_dim - 1] as i32
        );
    }

    #[test]
    fn cpu_verify_packed_trellis_dot_rejects_bad_word_count() {
        let k_dim = 64usize;
        let codes = synthetic_row_bytes(k_dim);
        let mut words = Vec::new();
        pack_trellis_u4_words(&codes, &mut words);
        let x = vec![1i8; k_dim];
        assert!(panics(|| cpu_verify_packed_trellis_dot(&codes, &words[..7], &x, k_dim)));
    }

    #[test]
    fn pack_w4nl64a8h_device_real_shape_2048x512() {
        let rows = 2048usize;
        let k_dim = 512usize;
        let codes = vec![0xA5u8; rows * k_dim / 2];
        let scales = vec![0x38u8; rows * k_dim / 64]; // E4M3 1.0
        let plane = pack_w4nl64a8h_device(&codes, &scales, rows, k_dim);
        assert_eq!(plane.codes_row_bytes, 256);
        assert_eq!(plane.scales_row_bytes, 8);
        assert_eq!(plane.codes_packed.len(), rows * 256);
        assert_eq!(plane.scales_e4m3.len(), rows * 8);

        // Row decode parity: device twin (kernel path) == relayout reference,
        // both through the same canonical row bytes.
        let mut dev = vec![0.0f32; k_dim];
        let mut reference = vec![0.0f32; k_dim];
        w4nl64a8h_device_row(&plane, 7, &mut dev);
        unpack_w4nl64a8h_row(&codes[7 * 256..8 * 256], &scales[7 * 8..8 * 8], k_dim, &mut reference);
        for k in 0..k_dim {
            assert_eq!(dev[k], reference[k], "k={k}");
        }
    }

    #[test]
    fn pack_w4nl64a8h_device_rejects_misaligned_shapes() {
        // k_dim not a multiple of 64.
        assert!(panics(|| pack_w4nl64a8h_device(&[0u8; 16], &[0u8; 1], 1, 96)));
        // codes len 31 != rows * k_dim / 2 = 32.
        assert!(panics(|| pack_w4nl64a8h_device(&[0u8; 31], &[0u8; 1], 1, 64)));
        // scales len 2 != rows * k_dim / 64 = 1.
        assert!(panics(|| pack_w4nl64a8h_device(&[0u8; 32], &[0u8; 2], 1, 64)));
        // k_dim = 128 -> code row 64 B (4-aligned) passes.
        let ok = pack_w4nl64a8h_device(&[0u8; 64], &[0u8; 2], 1, 128);
        assert_eq!(ok.codes_row_bytes, 64);
    }

    #[test]
    fn device_codebook_twin_matches_quant_ref_for_all_codes() {
        for code in 0..16u32 {
            assert_eq!(
                w4nl_code_to_f32_device(code) * W4NL_GLOBAL_SCALE,
                w4nl_decode_code(code as u8, 1.0),
                "code {code}"
            );
        }
        // Scale folding is exact binary arithmetic (codebook values and 2^-13).
        // codes [0x00, 0x0F] -> k0 lo=0 (-22), k1 hi=0 (-22), k2 lo=15 (+22),
        // k3 hi=0 (-22), scale E4M3 1.0. k_dim 4 < 64 is below the device-plane
        // minimum, so build the descriptor directly.
        let plane = PackedW4Nl64A8H {
            codes_packed: vec![0x00u8, 0x0F],
            scales_e4m3: vec![0x38u8], // E4M3 1.0
            rows: 1,
            k_dim: 4,
            codes_row_bytes: 2,
            scales_row_bytes: 1,
        };
        let mut out = vec![0.0f32; 4];
        w4nl64a8h_device_row(&plane, 0, &mut out);
        assert_eq!(out[0], -22.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[1], -22.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[2], 22.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[3], -22.0 * W4NL_GLOBAL_SCALE);
    }

    #[test]
    fn cpu_trellis_u4_and_u5_repack_preserve_every_code_bit_exact() {
        // U4: 16x128 single unit (1024 bytes). Set distinct nibbles per (row, col).
        let mut u4_src = vec![0u8; 16 * 64];
        for r in 0..16usize {
            for b in 0..64usize {
                let lo = ((r * 3 + b * 2) & 0xF) as u8;
                let hi = ((r * 5 + b * 2 + 1) & 0xF) as u8;
                u4_src[r * 64 + b] = lo | (hi << 4);
            }
        }
        let mut u4_dst = vec![0u8; 1024];
        repack_trellis_u4_unit_cpu(&u4_src, 16, 128, &mut u4_dst);
        for lane in 0..32usize {
            let o = lane * 32;
            let words: [u32; 8] = std::array::from_fn(|i| {
                u32::from_le_bytes(u4_dst[o + i * 4..o + i * 4 + 4].try_into().unwrap())
            });
            for c_in_lane in 0..4usize {
                let col = lane * 4 + c_in_lane;
                let w_hi = words[c_in_lane * 2]; // rows 15..8 in nibbles 0..7
                let w_lo = words[c_in_lane * 2 + 1]; // rows 7..0 in nibbles 0..7
                for r in 0..16usize {
                    let expected = if col % 2 == 0 {
                        u4_src[r * 64 + col / 2] & 0xF
                    } else {
                        u4_src[r * 64 + col / 2] >> 4
                    } as u32;
                    let got = if r >= 8 {
                        (w_hi >> ((15 - r) * 4)) & 0xF
                    } else {
                        (w_lo >> ((7 - r) * 4)) & 0xF
                    };
                    assert_eq!(got, expected, "u4 mismatch at r={r} col={col}");
                }
            }
        }

        // U5: 16x128 single unit (1280 bytes). Verify every 5-bit code in every lane.
        let mut u5_src = vec![0u8; 16 * 80];
        let mut expected_u5 = [[0u32; 128]; 16];
        for r in 0..16usize {
            for col in 0..128usize {
                let val = ((r * 17 + col * 7 + 3) & 31) as u32;
                expected_u5[r][col] = val;
                let bit = col * 5;
                let byte_i = bit / 8;
                let bit_off = bit % 8;
                u5_src[r * 80 + byte_i] |= ((val << bit_off) & 0xFF) as u8;
                if bit_off + 5 > 8 {
                    u5_src[r * 80 + byte_i + 1] |= (val >> (8 - bit_off)) as u8;
                }
            }
        }
        let mut u5_dst = vec![0u8; 1280];
        repack_trellis_u5_unit_cpu(&u5_src, 16, 128, &mut u5_dst);
        for lane in 0..32usize {
            let o = lane * 40;
            let d: [u32; 10] = std::array::from_fn(|i| {
                u32::from_le_bytes(u5_dst[o + i * 4..o + i * 4 + 4].try_into().unwrap())
            });
            let streams = [
                ((d[0] as u64) | ((d[1] as u64) << 32), d[2] & 0xFFFF),
                (
                    ((d[2] >> 16) as u64) | ((d[3] as u64) << 16) | (((d[4] & 0xFFFF) as u64) << 48),
                    d[4] >> 16,
                ),
                ((d[5] as u64) | ((d[6] as u64) << 32), d[7] & 0xFFFF),
                (
                    ((d[7] >> 16) as u64) | ((d[8] as u64) << 16) | (((d[9] & 0xFFFF) as u64) << 48),
                    d[9] >> 16,
                ),
            ];
            for (c_in_lane, &(lo, hi)) in streams.iter().enumerate() {
                let col = lane * 4 + c_in_lane;
                for q in 0..16usize {
                    let r = 15 - q;
                    let b = q * 5;
                    let got = if b + 5 <= 64 {
                        ((lo >> b) & 31) as u32
                    } else if b < 64 {
                        (((lo >> b) | ((hi as u64) << (64 - b))) & 31) as u32
                    } else {
                        (hi >> (b - 64)) & 31
                    };
                    assert_eq!(got, expected_u5[r][col], "u5 mismatch at r={r} col={col}");
                }
            }
        }
    }
}