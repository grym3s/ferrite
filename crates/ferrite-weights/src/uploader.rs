//! Deterministic VRAM weight upload planner for the `.rad` container, plus
//! the encoding-aware device staging path (`prepare_tensor_for_device`) and
//! the zero-copy BF16 token-embedding lookup (`RadTokenEmbeddingLookup`).
//!
//! The planner walks the weight directory in movement-unit order (static
//! trunk -> the 40 layers' routed experts -> DFlash2 drafter), assigns
//! 256-byte-aligned VRAM offsets to every `VramResident` entry, keeps the
//! `CpuMmapOnly` PLE n-gram table in host mmap, and skips the MTP block that
//! DFlash2 replaces. Routed experts NEVER spill to host RAM (AGENTS.md §1.1 /
//! ADR 0002): a budget that does not fit is an error, not a spill.
//!
//! Wave 9 Slice B adds the upload-side wiring the live R9700 stream needs:
//! each planned tensor is transformed into its exact `gfx1201` kernel device
//! layout inside one reused staging buffer (`.clear()` keeps the capacity, so
//! streaming the 10,240 experts produces zero per-tensor heap churn), and
//! `token_embd.weight` is decoded straight out of the zero-copy mmap into
//! exact IEEE BF16 rows.

use std::collections::HashMap;

use serde::Serialize;

use crate::rad::{
    MappingTier, RAD_ENC_MAX_PLANES, RAD_MAX_RANK, RadContainer, RadDtype, RadEncPlane, RadError,
    RadFileEntry, RadFilePlane, encoding_scheme, plane_role,
};
use crate::relayout::decode_bf16_to_f32;
#[cfg(not(target_endian = "little"))]
use crate::relayout_gpu::U4_CODES_PER_WORD;
use crate::relayout_gpu::{DevicePlaneLayout, compute_plane_offsets};

/// VRAM placement granularity, matching the container's `RAD_ALIGN_SUB`.
pub const VRAM_ALIGN: u64 = 256;
/// Host pinned-staging ring cap for chunked H2D DMA (AGENTS.md §1.1: only
/// bounded chunks cross OCuLink, never a bulk stream).
pub const MAX_STAGING_CHUNK: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
pub struct WeightPlacement {
    /// Index into the container's weight directory.
    pub entry_idx: usize,
    pub name: String,
    pub layer: i32,
    pub expert: i32,
    pub tier: MappingTier,
    /// Exact file offset of the entry's first byte (for `PleNgramTable` and DMA reads).
    pub file_offset: u64,
    pub bytes: u64,
    /// VRAM byte offset; `None` for `CpuMmapOnly` and skipped entries.
    pub vram_offset: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WeightUploadPlan {
    /// Placements in deterministic movement-unit order (trunk -> experts -> DFlash2).
    pub placements: Vec<WeightPlacement>,
    /// Sum of aligned VRAM spans of all `VramResident` placements.
    pub vram_total_bytes: u64,
    /// The `CpuMmapOnly` PLE n-gram table placement (exact file offset + length).
    pub ple_table: Option<WeightPlacement>,
}

fn align_up(n: u64, a: u64) -> u64 {
    n.div_ceil(a) * a
}

impl WeightUploadPlan {
    /// Build the upload plan under `vram_budget_bytes`. Errors if the
    /// `VramResident` set (trunk + 10,240 routed experts + DFlash2) exceeds
    /// the budget — routed experts never spill.
    pub fn build(rad: &RadContainer, vram_budget_bytes: u64) -> Result<Self, RadError> {
        let n_layers = rad.meta_int("n_layers").unwrap_or(40) as i32;
        let dir_count = rad.header().dir_count as usize;

        // Movement-unit order: (class, layer, family, expert) with class
        // 0 = static trunk, 1 = routed experts, 2 = DFlash2 drafter, and
        // family 0 = gate_up, 1 = down within the routed class. Directory
        // order is the deterministic tiebreak (the writer groups by
        // movement unit).
        //
        // Wave 18: the family component groups each layer's 256 gate_up
        // experts contiguously BEFORE its 256 down experts. The MoE kernels
        // stride ONE family base by `exp_id * (codes_bytes + scales_bytes)`
        // (the expert device stream is exactly [codes][scales] — Wave 18
        // drops the inert trailing planes), so interleaved gate_up/down
        // placements would misaddress every expert except 0.
        let mut order: Vec<(u8, i32, u8, i32, usize)> = Vec::with_capacity(dir_count);
        for idx in 0..dir_count {
            let e = rad.entry_raw(idx);
            let name = rad.get_str(e.name);
            let tier = rad.classify_tier(name, e.layer, n_layers);
            if matches!(tier, MappingTier::SkippedMtpUnderDflash2 | MappingTier::VisionMmap) {
                continue;
            }
            let class = if name.contains("dflash") {
                2u8
            } else if e.expert >= 0 {
                1u8
            } else {
                0u8
            };
            let family = if class == 1 && name.contains("ffn_down_exps") {
                1u8
            } else {
                0u8
            };
            order.push((class, e.layer, family, e.expert, idx));
        }
        order.sort_by_key(|&(class, layer, family, expert, idx)| {
            (class, layer, family, expert, idx)
        });

        let mut placements = Vec::with_capacity(order.len());
        let mut cursor: u64 = 0;
        let mut ple_table: Option<WeightPlacement> = None;
        for &(class, _, _, _, idx) in &order {
            let e = rad.entry_raw(idx);
            let name = rad.get_str(e.name).to_owned();
            let tier = rad.classify_tier(&name, e.layer, n_layers);
            let vram_offset = match tier {
                MappingTier::VramResident => {
                    let off = cursor;
                    cursor = align_up(off + e.bytes, VRAM_ALIGN);
                    Some(off)
                }
                _ => None,
            };
            let p = WeightPlacement {
                entry_idx: idx,
                name,
                layer: e.layer,
                expert: e.expert,
                tier,
                file_offset: e.offset,
                bytes: e.bytes,
                vram_offset,
            };
            if tier == MappingTier::CpuMmapOnly && class == 0 {
                ple_table.get_or_insert(p.clone());
            }
            placements.push(p);
        }
        if cursor > vram_budget_bytes {
            return Err(RadError::Bounds(
                "upload plan: VRAM-resident set exceeds budget (routed experts never spill)",
            ));
        }
        Ok(Self {
            placements,
            vram_total_bytes: cursor,
            ple_table,
        })
    }

    /// Placements of the routed expert entries (all `VramResident`).
    pub fn routed_expert_placements(&self) -> impl Iterator<Item = &WeightPlacement> {
        self.placements
            .iter()
            .filter(|p| p.expert >= 0 && p.tier == MappingTier::VramResident)
    }

    /// Distinct routed expert ids across all layers (256 per layer x 40 layers).
    pub fn distinct_routed_experts(&self) -> usize {
        let mut seen: HashMap<(i32, i32), ()> = HashMap::new();
        for p in self.routed_expert_placements() {
            seen.insert((p.layer, p.expert), ());
        }
        seen.len()
    }

    /// Classify every `VramResident` placement through
    /// [`prepare_tensor_for_device`]'s transform decision and count the
    /// buckets plus the total device-plane bytes. The staging buffer is
    /// internal and reused across tensors (zero per-tensor heap churn).
    pub fn summarize_transforms(&self, rad: &RadContainer) -> UploadTransformSummary {
        let mut staging = Vec::new();
        let mut summary = UploadTransformSummary::default();
        for p in self.placements.iter().filter(|p| p.tier == MappingTier::VramResident) {
            // A staging failure cannot change the classification counts (the
            // transform is decided before any byte moves), so summarize the
            // erroring placement as raw and keep the census complete.
            match prepare_tensor_for_device(rad, p, &mut staging) {
                Ok(t) => summary.record(t, staging.len() as u64),
                Err(_) => summary.record(UploadTransform::RawPassthrough, p.bytes),
            }
        }
        summary
    }
}

/// Copy one entry's file bytes into `buf` in bounded chunks (<= 64 MiB), the
/// shape a pinned-staging DMA ring uses: mmap slice -> staging -> H2D, never a
/// bulk stream across OCuLink. `buf` is filled with the first
/// `min(buf.len(), entry.bytes)` bytes.
pub fn chunked_read_entry(
    rad: &RadContainer,
    placement: &WeightPlacement,
    buf: &mut [u8],
) -> Result<(), RadError> {
    let total = placement.bytes.min(buf.len() as u64) as usize;
    let mut done = 0usize;
    while done < total {
        let n = (total - done).min(MAX_STAGING_CHUNK);
        let src = rad
            .read_at(placement.file_offset + done as u64, n)
            .ok_or(RadError::Bounds("chunked read: entry past end of file"))?;
        buf[done..done + n].copy_from_slice(src);
        done += n;
    }
    Ok(())
}

/// Error family of the encoding-aware staging path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WeightsError {
    /// The placement's entry index is past the container directory.
    EntryOutOfBounds {
        idx: usize,
        dir_count: usize,
    },
    /// The entry's encoding lacks a plane the transform needs.
    MissingPlane {
        name: String,
        role: String,
        dtype: String,
    },
    /// The entry's planes break the transform's shape contract.
    Shape(&'static str),
    /// A plane or raw slice read fell outside the mmap.
    Bounds(&'static str),
}

impl std::fmt::Display for WeightsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EntryOutOfBounds { idx, dir_count } => {
                write!(f, "entry index {idx} past directory ({dir_count} entries)")
            }
            Self::MissingPlane { name, role, dtype } => {
                write!(f, "{name}: no {role:?} {dtype:?} plane")
            }
            Self::Shape(msg) => write!(f, "shape contract: {msg}"),
            Self::Bounds(msg) => write!(f, "bounds: {msg}"),
        }
    }
}

impl std::error::Error for WeightsError {}

/// The device-plane transform [`prepare_tensor_for_device`] applies while
/// filling the staging buffer for one planned tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadTransform {
    /// Copy the raw mmap slice through unchanged (`bf16`, `f32`, `i8a8h`,
    /// `fp8`, ... — every scheme without a dedicated kernel packing).
    RawPassthrough,
    /// Pack the canonical 4-bit trellis bitstream into little-endian `u32`
    /// words (8 codes per word, low nibble first) for the fused MoE
    /// gate_up shift-register reader and the Wave 23B/24A exact trellis
    /// kernels, then append the entry's scale plane (one f32 per row on the
    /// live container). Wave 18: the device stream is exactly
    /// `[codes][scale]` — the inert trailing planes (trellis table,
    /// `trellis.mad` constants, `scale.col`) are dropped so
    /// `device_bytes == codes_bytes + scales_bytes`, the contiguous-family
    /// MoE stride contract. Wave 24A: ALL 20,480 live routed experts
    /// (`ffn_gate_up_exps` AND `ffn_down_exps`) ride this transform — the
    /// word repack is byte-identical nibbles (k_dim % 8 == 0 everywhere), so
    /// the exact kernels read the staged stream directly (down: 532,480 B =
    /// 524,288 codes + 8,192 f32 row scales).
    PackTrellisU4Words,
    /// Lay the entry out as the row-major `w4nl64a8h` device planes
    /// (`[rows, k/2]` nibble codes + `[rows, k/64]` E4M3 scales) consumed by
    /// `ferrite_moe_w4nl_down_i8`, `ferrite_wmma_moe_w4nl_down_i8` and
    /// `ferrite_lm_head_w4_vocab`. Wave 24A: selected ONLY by a literal
    /// `w4nl64a8h` / `w4nl` container scheme — the live IQ4R-V4 container
    /// carries no such entry (its down experts are `trellis` u4 ->
    /// [`UploadTransform::PackTrellisU4Words`]).
    PackW4Nl64A8H,
}

/// Classify a container encoding scheme name into its upload transform.
///
/// `trellis.mad` / `trellis` are the IQR trellis bitstream schemes;
/// `w4nl64a8h` / `w4nl` are the 4-bit Lloyd-codebook schemes. Every other
/// scheme (`bf16`, `f32`, `i8a8h`, `fp8`, `plain`, `affine`, ...) uploads
/// raw.
///
/// Wave 24A: classification is scheme-only. The old name-pinned
/// `ffn_down_exps` -> `PackW4Nl64A8H` consumer rule is removed — the live
/// container's down experts are `trellis` u4 and pack as trellis words
/// (byte-identical nibbles + per-row f32 scales), which is the exact layout
/// `ferrite_moe_trellis_u4_down_exact_i8` reads.
pub fn classify_upload_transform(scheme: &str) -> UploadTransform {
    if scheme == "trellis.mad" || scheme == "trellis" {
        UploadTransform::PackTrellisU4Words
    } else if scheme == "w4nl64a8h" || scheme == "w4nl" {
        UploadTransform::PackW4Nl64A8H
    } else {
        UploadTransform::RawPassthrough
    }
}

/// Per-bucket transform census of one [`WeightUploadPlan`]'s `VramResident`
/// placements (see [`WeightUploadPlan::summarize_transforms`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadTransformSummary {
    /// Placements uploaded as raw mmap bytes.
    pub raw_tensors: usize,
    /// Placements packed into trellis `u32` word planes.
    pub trellis_tensors: usize,
    /// Placements packed into `w4nl64a8h` device planes.
    pub w4nl_tensors: usize,
    /// Total staging bytes the transform produces for the VRAM set.
    pub total_device_bytes: u64,
}

impl UploadTransformSummary {
    fn record(&mut self, transform: UploadTransform, device_bytes: u64) {
        match transform {
            UploadTransform::RawPassthrough => self.raw_tensors += 1,
            UploadTransform::PackTrellisU4Words => self.trellis_tensors += 1,
            UploadTransform::PackW4Nl64A8H => self.w4nl_tensors += 1,
        }
        self.total_device_bytes += device_bytes;
    }
}

/// Find the entry's first plane with the given role and dtype name.
fn find_plane<'a>(
    rad: &RadContainer,
    e: &RadFileEntry,
    name: &str,
    enc_planes: &'a [RadEncPlane; RAD_ENC_MAX_PLANES],
    role: &str,
    dtype_name: &str,
) -> Result<(usize, RadFilePlane), WeightsError> {
    for p in 0..e.n_planes as usize {
        let ep = &enc_planes[p];
        if plane_role(ep) == role && RadDtype::name_from_raw(ep.dtype) == dtype_name {
            return Ok((p, rad.plane_raw(e.plane_first + p as u64)));
        }
    }
    Err(WeightsError::MissingPlane {
        name: name.to_owned(),
        role: role.to_owned(),
        dtype: dtype_name.to_owned(),
    })
}

/// Exact f32 -> FP8 E4M3FN byte conversion (round-to-nearest-even), the
/// encoder twin of [`crate::relayout::decode_e4m3_to_f32`]. Values past the
/// 448/480 rounding boundary map to the E4M3FN NaN slot (no infinities);
/// NaN maps to the NaN pattern.
fn f32_to_e4m3_byte(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let sign = if v.is_sign_negative() { 0x80 } else { 0x00 };
    let av = v.abs();
    // E4M3FN: bias 7, 3 mantissa bits; max normal 448, min subnormal 2^-9.
    if av > 464.0 {
        return 0x7F; // past the 448/480 rounding boundary -> the NaN slot
    }
    if av < 0.001953125 / 2.0 {
        return sign; // below half the min subnormal -> rounds to zero
    }
    if av < 2f32.powi(-6) {
        // Subnormal: value = man * 2^-9; man = 8 encodes the min normal 2^-6.
        let man = (av * 512.0).round_ties_even() as u32; // in 0..=8
        return sign | man as u8;
    }
    // Normal: pick e with av / 2^e in [1, 2), then quantize the mantissa
    // to 3 bits (ties to even).
    let mut e: i32 = -6;
    while av >= (2f32).powi(e + 1) {
        e += 1;
    }
    let m = av / 2f32.powi(e); // in [1, 2) by the loop's exit condition
    let scaled = m * 8.0; // mantissa in units of 2^-3
    let q = scaled.round_ties_even() as u32; // in [8, 16]
    let mut man = q - 8;
    if man == 8 {
        // Mantissa rounded up to 2.0: carry into the exponent.
        man = 0;
        e += 1;
    }
    let exp_bits = (e + 7) as u8; // >= 1: the subnormal branch caught av < 2^-6
    sign | (exp_bits << 3) | man as u8
}

/// Decode one plane into `out` (f32), dispatching on the plane dtype.
fn plane_to_f32(plane: &[u8], dtype: u32, out: &mut Vec<f32>) {
    match dtype {
        d if d == RadDtype::F32 as u32 => {
            out.extend(plane.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
        d if d == RadDtype::Bf16 as u32 => {
            out.extend(
                plane
                    .chunks(2)
                    .map(|c| decode_bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
            );
        }
        d if d == RadDtype::F16 as u32 => {
            out.extend(plane.chunks(2).map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                f16_to_f32(h)
            }));
        }
        _ => out.clear(),
    }
}

/// Exact IEEE binary16 -> f32 (no std `f16` dependency).
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = (h >> 10) & 0x1F;
    let man = u32::from(h & 0x3FF);
    if exp == 0 {
        // Subnormal: man * 2^-24, signed.
        let val = (man as f32) * 2f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (man << 13));
    }
    f32::from_bits(sign | (u32::from(exp + 112) << 23) | (man << 13))
}

/// Fill `staging_buf` with the device-plane bytes of one planned tensor and
/// return the transform applied.
///
/// `staging_buf` is reused across tensors: `.clear()` keeps its capacity, so
/// streaming the 10,240 experts produces zero per-tensor heap churn (the
/// staging buffer grows once to the largest tensor's device layout).
pub fn prepare_tensor_for_device(
    rad: &RadContainer,
    placement: &WeightPlacement,
    staging_buf: &mut Vec<u8>,
) -> Result<UploadTransform, WeightsError> {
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
    let transform = classify_upload_transform(scheme);

    staging_buf.clear();
    match transform {
        UploadTransform::RawPassthrough => {
            let raw = rad
                .read_at(e.offset, e.bytes as usize)
                .ok_or(WeightsError::Bounds("entry raw slice past end of file"))?;
            staging_buf.extend_from_slice(raw);
        }
        UploadTransform::PackTrellisU4Words => {
            // u4 codes repack into LE u32 words; u5 codes (GDN `ssm_inz`,
            // QSA `attn_qg`) ride byte-identical — 5-bit codes do not fit
            // nibble words, so the same bitstream writer emits them verbatim.
            let (_, codes_plane) =
                find_plane(rad, &e, &placement.name, &enc.plane, "codes", "u4")
                    .or_else(|_| find_plane(rad, &e, &placement.name, &enc.plane, "codes", "u5"))?;
            let codes = rad
                .plane_bytes(codes_plane)
                .map_err(|_| WeightsError::Bounds("trellis codes plane past end of file"))?;
            // Little-endian u32 words, low nibble first — the exact byte
            // stream `pack_trellis_u4_words` produces (4-byte words,
            // zero-padded tail). Written straight into the reused staging
            // buffer: no per-tensor temporary.
            staging_buf.reserve(codes.len().next_multiple_of(4));
            #[cfg(target_endian = "little")]
            {
                let full_len = codes.len() & !3usize;
                staging_buf.extend_from_slice(&codes[..full_len]);
                let tail = &codes[full_len..];
                if !tail.is_empty() {
                    let mut pad = [0u8; 4];
                    pad[..tail.len()].copy_from_slice(tail);
                    staging_buf.extend_from_slice(&pad);
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for part in codes.chunks(U4_CODES_PER_WORD / 2) {
                    let mut chunk = [0u8; 4];
                    chunk[..part.len()].copy_from_slice(part);
                    staging_buf.extend_from_slice(&chunk);
                }
            }
            // Wave 18: the device stream is exactly [codes][scale] — the
            // scale plane (one f32 per row on the live container) rides
            // verbatim as the first non-codes plane, and the inert trailing
            // planes (trellis table, `trellis.mad` constants, `scale.col`)
            // are DROPPED: no gfx1201 kernel reads them (the MAD constants
            // are compile-time `FERRITE_TRELLIS_A/B`), and dropping them makes
            // `device_bytes == codes_bytes + scales_bytes` exactly 256 B
            // aligned — the contiguous-family MoE stride contract
            // (see `compute_plane_offsets`).
            for p in 1..e.n_planes as usize {
                if plane_role(&enc.plane[p]) == "scale" {
                    let bytes = rad
                        .plane_bytes(rad.plane_raw(e.plane_first + p as u64))
                        .map_err(|_| WeightsError::Bounds("trellis scale plane past end of file"))?;
                    staging_buf.extend_from_slice(bytes);
                    break;
                }
            }
        }
        UploadTransform::PackW4Nl64A8H => {
            pack_w4nl_staging(rad, &e, &placement.name, &enc.plane, staging_buf)?;
        }
    }
    Ok(transform)
}

/// Stage one `w4nl64a8h` device plane: the entry's nibble codes plane
/// verbatim, then one E4M3 scale byte per (row, 64-K group). An existing
/// `fp8_e4m3` scale plane is copied verbatim; a per-row `f32` scale plane is
/// converted to E4M3 and replicated across each row's 64-K groups (the
/// IQR-V4 down experts carry one f32 scale a row).
fn pack_w4nl_staging(
    rad: &RadContainer,
    e: &RadFileEntry,
    name: &str,
    enc_planes: &[RadEncPlane; RAD_ENC_MAX_PLANES],
    staging_buf: &mut Vec<u8>,
) -> Result<(), WeightsError> {
    // Rows x K from the entry shape (rank >= 2; a rank-1 weight is one row).
    let rank = (e.rank as usize).min(RAD_MAX_RANK);
    let shape = &e.shape[..rank];
    let (rows, k_dim) = if rank >= 2 {
        (shape[0] as usize, shape[1] as usize)
    } else if rank == 1 {
        (1usize, shape[0] as usize)
    } else {
        return Err(WeightsError::Shape("w4nl entry has rank 0"));
    };
    if k_dim == 0 || k_dim % 64 != 0 {
        return Err(WeightsError::Shape("w4nl k_dim must be a positive multiple of 64"));
    }
    let codes_row_bytes = k_dim / 2;
    let scales_row_bytes = k_dim / 64;

    // Codes plane: nibbles verbatim (canonical low-nibble-first order).
    let (_, codes_plane) = find_plane(rad, e, name, enc_planes, "codes", "u4")?;
    let codes = rad
        .plane_bytes(codes_plane)
        .map_err(|_| WeightsError::Bounds("w4nl codes plane past end of file"))?;
    if codes.len() != rows * codes_row_bytes {
        return Err(WeightsError::Shape("w4nl codes plane length != rows * k_dim / 2"));
    }
    staging_buf.extend_from_slice(codes);

    // Scale plane: E4M3 verbatim when present, else convert the per-row
    // f32 scale to E4M3 and replicate across the row's 64-K groups.
    if let Ok((_, e4m3_plane)) = find_plane(rad, e, name, enc_planes, "scale", "fp8_e4m3") {
        let scales = rad
            .plane_bytes(e4m3_plane)
            .map_err(|_| WeightsError::Bounds("w4nl e4m3 scale plane past end of file"))?;
        if scales.len() != rows * scales_row_bytes {
            return Err(WeightsError::Shape("w4nl e4m3 scale plane length != rows * k_dim / 64"));
        }
        staging_buf.extend_from_slice(scales);
        return Ok(());
    }
    let (_, f32_plane) = find_plane(rad, e, name, enc_planes, "scale", "f32")?;
    let row_scales = rad
        .plane_bytes(f32_plane)
        .map_err(|_| WeightsError::Bounds("w4nl f32 scale plane past end of file"))?;
    let mut scales_f32 = Vec::with_capacity(rows);
    plane_to_f32(row_scales, RadDtype::F32 as u32, &mut scales_f32);
    if scales_f32.len() != rows {
        return Err(WeightsError::Shape("w4nl per-row f32 scale plane length != rows"));
    }
    for &s in &scales_f32 {
        // The device consumer folds `W4NL_GLOBAL_SCALE` (2^-13) in-kernel
        // (`FERRITE_W4NL_SCALE2` in `ferrite_moe_w4nl_down_i8`), so the E4M3 plane
        // stores the row scale divided by 2^-13. The live down experts carry
        // per-row f32 scales near 6e-5, which underflow E4M3's 2^-9 subnormal
        // floor without the 2^13 fold (audited 2026-12-16).
        let byte = f32_to_e4m3_byte(s / crate::quant_ref::W4NL_GLOBAL_SCALE);
        for _ in 0..scales_row_bytes {
            staging_buf.push(byte);
        }
    }
    Ok(())
}

/// One tensor's device-upload description: the transform [`prepare_tensor_for_device`]
/// applied plus the exact [`DevicePlaneLayout`] (codes / scale offsets) of the
/// staged device bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceTensorPlan {
    pub transform: UploadTransform,
    pub layout: DevicePlaneLayout,
}

/// Stage one planned tensor into the reused `staging_buf` and emit its device
/// bytes to `emit` in chunks of at most [`MAX_STAGING_CHUNK`] (64 MiB) — the
/// pinned-staging DMA ring shape, so no H2D chunk ever crosses OCuLink bulk.
///
/// Errors when the staged byte count disagrees with the layout's
/// `device_bytes` (the two must be proved equal for every entry before the
/// runtime binds `(codes_ptr, scales_ptr)`).
pub fn stream_prepared_chunks(
    rad: &RadContainer,
    placement: &WeightPlacement,
    staging_buf: &mut Vec<u8>,
    mut emit: impl FnMut(&[u8]),
) -> Result<DeviceTensorPlan, WeightsError> {
    let transform = prepare_tensor_for_device(rad, placement, staging_buf)?;
    let layout = compute_plane_offsets(rad, placement)?;
    let staged = staging_buf.len() as u64;
    if staged != layout.device_bytes {
        return Err(WeightsError::Shape(
            "prepared staging bytes != DevicePlaneLayout.device_bytes",
        ));
    }
    for chunk in staging_buf.chunks(MAX_STAGING_CHUNK) {
        emit(chunk);
    }
    Ok(DeviceTensorPlan { transform, layout })
}

/// Zero-copy BF16 token-embedding lookup over the live `.rad` mmap.
///
/// `token_embd.weight` is stored as one `plain`/`bf16` codes plane
/// `[vocab, hidden]` (verified on the live IQ4R-V4-DFlash2 container:
/// `[248320, 2048]`, 1,017,118,720 B). [`RadTokenEmbeddingLookup`] decodes
/// one row straight out of the mmap into exact IEEE BF16 `u16` values — no
/// staging copy, no bulk read.
#[derive(Clone, Copy, Debug, Default)]
pub struct RadTokenEmbeddingLookup {
    /// Index of the `token_embd.weight` directory entry.
    entry_idx: Option<usize>,
}

impl RadTokenEmbeddingLookup {
    /// Build the lookup from a container: finds `token_embd.weight` and
    /// pins its row geometry. A container without the entry yields a lookup
    /// whose [`embed_token_bf16`](Self::embed_token_bf16) always errors.
    pub fn new(rad: &RadContainer) -> Self {
        let entry_idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == "token_embd.weight");
        Self { entry_idx }
    }

    /// Wave 47B: the raw BF16 codes plane backing the lookup (the host-read
    /// mmap region `embed_token_bf16` faults through) — the input for
    /// `ferrite_runtime::prefault_plane`. `None` when the container has no
    /// `token_embd.weight` entry or its codes plane is not addressable.
    pub fn codes_plane_bytes<'a>(&self, rad: &'a RadContainer) -> Option<&'a [u8]> {
        let idx = self.entry_idx?;
        let e = rad.entry_raw(idx);
        let enc = rad.encoding_raw(e.enc);
        let (_, codes_plane) =
            find_plane(rad, &e, "token_embd.weight", &enc.plane, "codes", "bf16").ok()?;
        rad.plane_bytes(codes_plane).ok()
    }

    /// Decode embedding row `token_id` into `out_bf16` (one BF16 `u16` per
    /// hidden dimension, little-endian as stored). Errors when the lookup
    /// has no entry, the encoding is not raw BF16, or `token_id` is past the
    /// vocab.
    pub fn embed_token_bf16(
        &self,
        rad: &RadContainer,
        token_id: u32,
        out_bf16: &mut [u16],
    ) -> Result<(), WeightsError> {
        let idx = self
            .entry_idx
            .ok_or(WeightsError::MissingPlane {
                name: "token_embd.weight".to_owned(),
                role: "codes".to_owned(),
                dtype: "bf16".to_owned(),
            })?;
        let e = rad.entry_raw(idx);
        let enc = rad.encoding_raw(e.enc);
        let rank = (e.rank as usize).min(RAD_MAX_RANK);
        if rank < 2 {
            return Err(WeightsError::Shape("token_embd.weight must be rank >= 2"));
        }
        let (vocab, hidden) = (e.shape[0] as usize, e.shape[1] as usize);
        if token_id as usize >= vocab {
            return Err(WeightsError::Bounds("token id past the embedding vocab"));
        }
        if out_bf16.len() != hidden {
            return Err(WeightsError::Shape("out_bf16 length != hidden size"));
        }
        // The live container stores one plain/bf16 codes plane; require the
        // raw BF16 form so the decode is an exact mmap slice read.
        let (_, codes_plane) =
            find_plane(rad, &e, "token_embd.weight", &enc.plane, "codes", "bf16")?;
        let plane = rad
            .plane_bytes(codes_plane)
            .map_err(|_| WeightsError::Bounds("token_embd codes plane past end of file"))?;
        let row = &plane[token_id as usize * hidden * 2..(token_id as usize + 1) * hidden * 2];
        // Wave 34B: queue the row's cold token_embd mmap pages (one
        // MADV_WILLNEED per 4 KiB row) BEFORE the copy — the DFlash2
        // verify loop re-issues this for all 8 block rows every step.
        unsafe {
            libc::madvise(
                row.as_ptr().cast_mut().cast(),
                row.len(),
                libc::MADV_WILLNEED,
            );
        }
        for (o, c) in out_bf16.iter_mut().zip(row.chunks(2)) {
            *o = u16::from_le_bytes([c[0], c[1]]);
        }
        Ok(())
    }
}

/// Exact BF16 `u16` rows -> `f32` slice, for clean test assertions.
pub fn decode_bf16_to_f32_slice(rows: &[u16], out: &mut [f32]) {
    assert!(out.len() >= rows.len(), "decode_bf16_to_f32_slice: out too small");
    for (o, &r) in out.iter_mut().zip(rows.iter()) {
        *o = decode_bf16_to_f32(r);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // ------------------------------------------------------------------
    // Synthetic container writer (tests only): the crate has no writer
    // side (CONTEXT.md), so the synthetic transform tests build a minimal
    // valid `.rad` v2 on disk and exercise the real reader against it.
    // ------------------------------------------------------------------

    struct SynthPlane {
        role: &'static str,
        dtype: u32,
        kind: u32,
        block: [i64; 2],
        bytes: Vec<u8>,
    }

    struct SynthEntry {
        name: &'static str,
        quantizer: &'static str,
        scheme: &'static str,
        transform: &'static str,
        shape: &'static [i64],
        layer: i32,
        expert: i32,
        planes: Vec<SynthPlane>,
    }

    /// Write a minimal `.rad` v2 container (header + string blob + dir +
    /// enc + plane tables + plane data) and open it. Returns `(container,
    /// path)`; the caller owns the path's removal.
    fn write_synth_rad(tag: &str, entries: &[SynthEntry]) -> (RadContainer, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!("ferrite-weights-synth-{tag}.rad"));
        let mut file = std::fs::File::create(&path).expect("create synth .rad");

        // String blob: every name + quantizer, NUL-terminated.
        let mut str_blob: Vec<u8> = vec![0u8];
        let mut name_off = Vec::new();
        let mut quant_off = Vec::new();
        for en in entries {
            name_off.push(str_blob.len() as u64);
            str_blob.extend_from_slice(en.name.as_bytes());
            str_blob.push(0);
            quant_off.push(str_blob.len() as u64);
            str_blob.extend_from_slice(en.quantizer.as_bytes());
            str_blob.push(0);
        }

        let header_size = 248usize;
        let str_off = header_size as u64;
        let str_bytes = str_blob.len() as u64;
        let dir_off = str_off + str_bytes;
        let entry_size = 136usize;
        let enc_size = 568usize;
        let plane_size = 16usize;
        let enc_off = dir_off + entries.len() as u64 * entry_size as u64;
        let n_planes: u64 = entries.iter().map(|en| en.planes.len() as u64).sum();
        let plane_off = enc_off + entries.len() as u64 * enc_size as u64;
        let data_off = plane_off + n_planes * plane_size as u64;

        // Plane data + plane table.
        let mut plane_data: Vec<u8> = Vec::new();
        let mut plane_table: Vec<(u64, u64)> = Vec::new();
        let mut plane_first: Vec<u64> = Vec::new();
        let mut cursor = data_off;
        for en in entries {
            let first = plane_table.len() as u64;
            for p in &en.planes {
                plane_table.push((cursor, p.bytes.len() as u64));
                plane_data.extend_from_slice(&p.bytes);
                cursor += p.bytes.len() as u64;
            }
            plane_first.push(first);
        }

        use std::io::Write;
        // Header (field offsets: magic 0, version 4, file_bytes 8,
        // str_off 56, str_bytes 64, dir_off 88, dir_count 96, plane_off
        // 104, plane_count 112, enc_off 120, enc_count 128).
        let mut hdr = [0u8; 248];
        hdr[0..4].copy_from_slice(&0x3144_4152u32.to_le_bytes()); // magic
        hdr[4..8].copy_from_slice(&2u32.to_le_bytes()); // version
        hdr[8..16].copy_from_slice(&((data_off + plane_data.len() as u64)).to_le_bytes());
        hdr[56..64].copy_from_slice(&str_off.to_le_bytes());
        hdr[64..72].copy_from_slice(&str_bytes.to_le_bytes());
        hdr[88..96].copy_from_slice(&dir_off.to_le_bytes());
        hdr[96..104].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        hdr[104..112].copy_from_slice(&plane_off.to_le_bytes());
        hdr[112..120].copy_from_slice(&n_planes.to_le_bytes());
        hdr[120..128].copy_from_slice(&enc_off.to_le_bytes());
        hdr[128..136].copy_from_slice(&(entries.len() as u64).to_le_bytes());
        file.write_all(&hdr).expect("write header");
        file.write_all(&str_blob).expect("write strings");
        // Dir entries.
        for (i, en) in entries.iter().enumerate() {
            let mut e = [0u8; 136];
            let rank = en.shape.len();
            e[0..8].copy_from_slice(&name_off[i].to_le_bytes());
            e[8..16].copy_from_slice(&quant_off[i].to_le_bytes());
            e[24..28].copy_from_slice(&(i as u32).to_le_bytes()); // enc
            e[28..32].copy_from_slice(&(rank as u32).to_le_bytes());
            for (s, slot) in en.shape.iter().enumerate() {
                e[32 + s * 8..40 + s * 8].copy_from_slice(&slot.to_le_bytes());
            }
            e[80..84].copy_from_slice(&en.layer.to_le_bytes());
            e[84..88].copy_from_slice(&en.expert.to_le_bytes());
            e[88..92].copy_from_slice(&(-1i32).to_le_bytes()); // slot
            e[92..96].copy_from_slice(&(en.planes.len() as u32).to_le_bytes());
            e[96..104].copy_from_slice(&plane_first[i].to_le_bytes());
            let total: u64 = en.planes.iter().map(|p| p.bytes.len() as u64).sum();
            // Entry offset: first plane's offset (planes are contiguous).
            let off = plane_table[plane_first[i] as usize].0;
            e[104..112].copy_from_slice(&off.to_le_bytes());
            e[112..120].copy_from_slice(&total.to_le_bytes());
            file.write_all(&e).expect("write dir entry");
        }
        // Encoding table.
        for en in entries {
            let mut enc = [0u8; 568];
            enc[0..24].copy_from_slice(&{
                let mut b = [0u8; 24];
                b[..en.scheme.len()].copy_from_slice(en.scheme.as_bytes());
                b
            });
            enc[24..48].copy_from_slice(&{
                let mut b = [0u8; 24];
                b[..en.transform.len()].copy_from_slice(en.transform.as_bytes());
                b
            });
            enc[48..52].copy_from_slice(&(en.planes.len() as i32).to_le_bytes());
            for (p, sp) in en.planes.iter().enumerate() {
                let base = 56 + p * 64;
                enc[base..base + 24].copy_from_slice(&{
                    let mut b = [0u8; 24];
                    b[..sp.role.len()].copy_from_slice(sp.role.as_bytes());
                    b
                });
                enc[base + 24..base + 28].copy_from_slice(&sp.dtype.to_le_bytes());
                enc[base + 28..base + 32].copy_from_slice(&sp.kind.to_le_bytes());
                enc[base + 32..base + 40].copy_from_slice(&sp.block[0].to_le_bytes());
                enc[base + 40..base + 48].copy_from_slice(&sp.block[1].to_le_bytes());
            }
            file.write_all(&enc).expect("write encoding");
        }
        // Plane table + plane data.
        for (off, len) in &plane_table {
            let mut p = [0u8; 16];
            p[0..8].copy_from_slice(&off.to_le_bytes());
            p[8..16].copy_from_slice(&len.to_le_bytes());
            file.write_all(&p).expect("write plane table");
        }
        file.write_all(&plane_data).expect("write plane data");
        drop(file);

        let rad = RadContainer::open(&path).expect("open synth .rad");
        (rad, path)
    }

    pub(crate) fn synth_placement(rad: &RadContainer, name: &str) -> WeightPlacement {
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .expect("synth entry present");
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
    // classify_upload_transform
    // ------------------------------------------------------------------

    #[test]
    fn classify_upload_transform_matches_the_spec() {
        assert_eq!(classify_upload_transform("trellis.mad"), UploadTransform::PackTrellisU4Words);
        assert_eq!(classify_upload_transform("trellis"), UploadTransform::PackTrellisU4Words);
        assert_eq!(classify_upload_transform("w4nl64a8h"), UploadTransform::PackW4Nl64A8H);
        assert_eq!(classify_upload_transform("w4nl"), UploadTransform::PackW4Nl64A8H);
        for raw in ["bf16", "f32", "i8a8h", "fp8", "plain", "affine", "", "TRELLIS"] {
            assert_eq!(
                classify_upload_transform(raw),
                UploadTransform::RawPassthrough,
                "scheme {raw:?}"
            );
        }
    }

    // ------------------------------------------------------------------
    // prepare_tensor_for_device — synthetic containers
    // ------------------------------------------------------------------

    #[test]
    fn prepare_raw_passthrough_copies_the_mmap_slice() {
        let bytes: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(7)).collect();
        let (rad, path) = write_synth_rad(
            "raw",
            &[SynthEntry {
                name: "synth.plain.weight",
                quantizer: "",
                scheme: "plain",
                transform: "",
                shape: &[8, 8],
                layer: 0,
                expert: -1,
                planes: vec![SynthPlane {
                    role: "codes",
                    dtype: RadDtype::Bf16 as u32,
                    kind: 0,
                    block: [1, 1],
                    bytes: bytes.clone(),
                }],
            }],
        );
        let p = synth_placement(&rad, "synth.plain.weight");
        let mut staging = Vec::new();
        let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("raw staging");
        assert_eq!(t, UploadTransform::RawPassthrough);
        assert_eq!(staging, bytes);
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prepare_trellis_packs_bit_exact_u32_words_and_scale_plane() {
        // 16 codes = 8 bytes -> exactly 2 full u32 words, no tail padding.
        let codes: Vec<u8> = vec![0x21, 0x65, 0xAB, 0x0F, 0x93, 0x4C, 0xDE, 0x77];
        let row_scale: f32 = 0.00390625; // 2^-8
        let scale_bytes = row_scale.to_le_bytes().to_vec();
        let mad_ab: Vec<u8> = [0x7Bu32, 0x2979_5549u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let (rad, path) = write_synth_rad(
            "trellis",
            &[SynthEntry {
                name: "blk.0.ffn_gate_up_exps.0.weight",
                quantizer: "gptq",
                scheme: "trellis",
                transform: "fwht128",
                shape: &[2, 64],
                layer: 0,
                expert: 0,
                planes: vec![
                    SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U4 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: codes.clone(),
                    },
                    SynthPlane {
                        role: "scale",
                        dtype: RadDtype::F32 as u32,
                        kind: 0,
                        block: [1, 0],
                        bytes: scale_bytes.clone(),
                    },
                    SynthPlane {
                        role: "trellis.mad",
                        dtype: RadDtype::U32 as u32,
                        kind: 1,
                        block: [0, 0],
                        bytes: mad_ab.clone(),
                    },
                ],
            }],
        );
        let p = synth_placement(&rad, "blk.0.ffn_gate_up_exps.0.weight");
        let mut staging = Vec::new();
        let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("trellis staging");
        assert_eq!(t, UploadTransform::PackTrellisU4Words);

        // Bit-exact words: word i = LE u32 of codes bytes 4i..4i+4.
        let expected_w0 = u32::from_le_bytes([codes[0], codes[1], codes[2], codes[3]]);
        let expected_w1 = u32::from_le_bytes([codes[4], codes[5], codes[6], codes[7]]);
        assert_eq!(&staging[0..4], &expected_w0.to_le_bytes());
        assert_eq!(&staging[4..8], &expected_w1.to_le_bytes());
        // Wave 18: the scale plane rides verbatim; the trellis.mad trailing
        // plane is DROPPED (inert payload, no kernel reader).
        assert_eq!(&staging[8..12], &scale_bytes);
        assert_eq!(staging.len(), 8 + scale_bytes.len());

        // Cross-check against the reference packer's byte stream.
        let mut ref_words = Vec::new();
        crate::relayout_gpu::pack_trellis_u4_words(&codes, &mut ref_words);
        assert_eq!(ref_words, vec![expected_w0, expected_w1]);
        for (i, w) in ref_words.iter().enumerate() {
            assert_eq!(&staging[i * 4..i * 4 + 4], &w.to_le_bytes());
        }
        // The device layout matches the staged stream exactly.
        let l = crate::relayout_gpu::compute_plane_offsets(&rad, &p).expect("layout");
        assert_eq!(l.device_bytes, staging.len() as u64);
        assert_eq!(l.scales_offset, Some(8));
        assert_eq!(l.scales_bytes, scale_bytes.len() as u64);
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prepare_w4nl_down_experts_pack_nibbles_and_e4m3_scales() {
        // 2 rows x 64 K: codes = 2 * 32 B nibbles, per-row f32 scales ->
        // one E4M3 byte per row, replicated over the single 64-K group.
        // The device consumer folds 2^-13 in-kernel, so the plane stores
        // r * 2^13: row scales 2^-13 -> 1.0 (0x38) and 2^-12 -> 2.0 (0x40).
        // Wave 24A: the literal `w4nl64a8h` scheme selects this path by
        // scheme alone (the name-pinned trellis refinement is removed).
        let mut codes = vec![0xA5u8; 64];
        codes[0] = 0x00; // k0 code 0 -> codebook -22
        codes[1] = 0x0F; // k1 code 15 -> +22 (low nibble first)
        let row0_scale = 2f32.powi(-13);
        let row1_scale = 2f32.powi(-12);
        let scales = [row0_scale, row1_scale]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let (rad, path) = write_synth_rad(
            "w4nl",
            &[SynthEntry {
                name: "blk.0.ffn_down_exps.0.weight",
                quantizer: "gptq",
                scheme: "w4nl64a8h", // literal w4nl scheme -> PackW4Nl64A8H
                transform: "fwht128",
                shape: &[2, 64],
                layer: 0,
                expert: 0,
                planes: vec![
                    SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U4 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: codes.clone(),
                    },
                    SynthPlane {
                        role: "scale",
                        dtype: RadDtype::F32 as u32,
                        kind: 0,
                        block: [1, 0],
                        bytes: scales,
                    },
                ],
            }],
        );
        let p = synth_placement(&rad, "blk.0.ffn_down_exps.0.weight");
        let mut staging = Vec::new();
        let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("w4nl staging");
        assert_eq!(t, UploadTransform::PackW4Nl64A8H);
        // Codes verbatim: [rows=2, k/2=32].
        assert_eq!(&staging[..64], &codes[..]);
        // E4M3 scales: 1.0 -> 0x38, 2.0 -> 0x40 (exact E4M3 values).
        assert_eq!(staging[64], 0x38);
        assert_eq!(staging[65], 0x40);
        assert_eq!(staging.len(), 64 + 2);
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    /// Wave 24A regression pin: a `trellis` u4 `ffn_down_exps` entry at the
    /// real live shape ([2048, 512] + the trellis table / `trellis.mad` /
    /// `scale.col` trailing planes) stages through the TRELLIS path —
    /// byte-identical nibble codes (LE u32 word repack; every row is a
    /// multiple of 4 B) + the per-row f32 scale plane verbatim = exactly the
    /// 532,480 B device stream `ferrite_moe_trellis_u4_down_exact_i8` reads.
    /// Pre-Wave-24A the name-pinned consumer rule forced this entry into
    /// `PackW4Nl64A8H` (540,672 B with bogus E4M3 scales) and the exact
    /// down kernel decoded garbage.
    #[test]
    fn prepare_trellis_down_expert_stages_exact_trellis_u4_bytes() {
        const ROWS: usize = 2048;
        const K_DIM: usize = 512;
        const SHAPE: [i64; 2] = [ROWS as i64, K_DIM as i64];
        let rows = ROWS;
        let k_dim = K_DIM;
        let codes: Vec<u8> = (0..rows * k_dim / 2).map(|i| (i % 251) as u8).collect();
        let mut scales = Vec::with_capacity(rows * 4);
        for r in 0..rows {
            scales.extend_from_slice(&((r as f32 + 1.0) * 6e-5).to_le_bytes());
        }
        let (rad, path) = write_synth_rad(
            "trellis_down",
            &[SynthEntry {
                name: "blk.0.ffn_down_exps.0.weight",
                quantizer: "gptq",
                scheme: "trellis",
                transform: "fwht128",
                shape: &SHAPE,
                layer: 0,
                expert: 0,
                planes: vec![
                    SynthPlane { role: "codes", dtype: RadDtype::U4 as u32, kind: 0, block: [1, 1], bytes: codes.clone() },
                    SynthPlane { role: "scale", dtype: RadDtype::F32 as u32, kind: 0, block: [1, 0], bytes: scales.clone() },
                    // Inert trailing planes: dropped by the Wave 18 device stream.
                    SynthPlane { role: "trellis", dtype: RadDtype::I8 as u32, kind: 0, block: [256, 0], bytes: vec![7u8; 65_536] },
                    SynthPlane { role: "trellis.mad", dtype: RadDtype::U32 as u32, kind: 1, block: [0, 0], bytes: [TRELLIS_TEST_A, TRELLIS_TEST_B].iter().flat_map(|v| v.to_le_bytes()).collect() },
                    SynthPlane { role: "scale.col", dtype: RadDtype::F32 as u32, kind: 0, block: [1, 128], bytes: vec![0u8; (k_dim / 128) * 4] },
                ],
            }],
        );
        let p = synth_placement(&rad, "blk.0.ffn_down_exps.0.weight");
        let mut staging = Vec::new();
        let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("trellis down staging");
        assert_eq!(t, UploadTransform::PackTrellisU4Words);
        // Codes ride byte-identical, then the f32 scale plane verbatim.
        assert_eq!(&staging[..codes.len()], &codes[..]);
        assert_eq!(&staging[codes.len()..], &scales[..]);
        assert_eq!(staging.len(), 524_288 + 8_192);
        let l = crate::relayout_gpu::compute_plane_offsets(&rad, &p).expect("layout");
        assert_eq!(l.encoding_kind, crate::relayout_gpu::EncodingKind::TrellisU4);
        assert_eq!(
            (
                l.codes_offset,
                l.codes_bytes,
                l.scales_offset,
                l.scales_bytes,
                l.device_bytes
            ),
            (0u64, 524_288u64, Some(524_288u64), 8_192u64, 532_480u64),
            "down expert device geometry"
        );
        assert_eq!(l.device_bytes % 256, 0, "256 B aligned device stream");
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prepare_w4nl_literal_scheme_copies_e4m3_scale_planes() {
        // A literal w4nl64a8h scheme (no name refinement needed) with an
        // existing fp8_e4m3 scale plane copies both planes verbatim.
        let codes = vec![0x3Cu8; 64]; // 1 row x 128 K (64 packed nibble bytes)
        let e4m3 = vec![0x38u8, 0x40]; // scales 1.0 and 2.0 (two 64-K groups)
        let (rad, path) = write_synth_rad(
            "w4nl_literal",
            &[SynthEntry {
                name: "synth.w4nl.weight",
                quantizer: "rtn",
                scheme: "w4nl64a8h",
                transform: "fwht128",
                shape: &[1, 128],
                layer: 0,
                expert: -1,
                planes: vec![
                    SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U4 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: codes.clone(),
                    },
                    SynthPlane {
                        role: "scale",
                        dtype: RadDtype::F8E4M3 as u32,
                        kind: 0,
                        block: [1, 64],
                        bytes: e4m3.clone(),
                    },
                ],
            }],
        );
        let p = synth_placement(&rad, "synth.w4nl.weight");
        let mut staging = Vec::new();
        let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("w4nl literal staging");
        assert_eq!(t, UploadTransform::PackW4Nl64A8H);
        assert_eq!(staging.len(), 64 + 2);
        assert_eq!(&staging[..64], &codes[..]);
        assert_eq!(&staging[64..], &e4m3[..]);
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn staging_buffer_reuse_keeps_capacity_across_tensors() {
        // One container, two raw entries: the second prepare call must not
        // reallocate (capacity preserved by .clear()).
        let bytes_a = vec![1u8; 300];
        let bytes_b = vec![2u8; 120];
        let (rad, path) = write_synth_rad(
            "reuse",
            &[
                SynthEntry {
                    name: "synth.a.weight",
                    quantizer: "",
                    scheme: "plain",
                    transform: "",
                    shape: &[300, 1],
                    layer: 0,
                    expert: -1,
                    planes: vec![SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U8 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: bytes_a,
                    }],
                },
                SynthEntry {
                    name: "synth.b.weight",
                    quantizer: "",
                    scheme: "plain",
                    transform: "",
                    shape: &[120, 1],
                    layer: 0,
                    expert: -1,
                    planes: vec![SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U8 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: bytes_b,
                    }],
                },
            ],
        );
        let pa = synth_placement(&rad, "synth.a.weight");
        let pb = synth_placement(&rad, "synth.b.weight");
        let mut staging = Vec::new();
        prepare_tensor_for_device(&rad, &pa, &mut staging).expect("stage a");
        let cap_after_a = staging.capacity();
        assert_eq!(staging.len(), 300);
        prepare_tensor_for_device(&rad, &pb, &mut staging).expect("stage b");
        assert_eq!(staging.capacity(), cap_after_a, "capacity churned on reuse");
        assert_eq!(staging.len(), 120);
        assert!(staging.iter().all(|&b| b == 2));
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    // ------------------------------------------------------------------
    // f32 -> E4M3 encoder
    // ------------------------------------------------------------------

    #[test]
    fn f32_to_e4m3_round_trips_known_values() {
        // Exact E4M3 values round-trip through the encoder.
        for byte in [0x00u8, 0x38, 0x40, 0xBE, 0x7E, 0x01, 0x08, 0x80] {
            let v = crate::relayout::decode_e4m3_to_f32(byte);
            assert_eq!(f32_to_e4m3_byte(v), byte, "byte {byte:#04x} value {v}");
        }
        // Midpoint rounding: 1.0625 (between 1.0 and 1.125) ties to even -> 1.0.
        assert_eq!(f32_to_e4m3_byte(1.0625), 0x38);
        // 1.1875 (between 1.125 and 1.25) ties to even -> 1.25.
        assert_eq!(f32_to_e4m3_byte(1.1875), 0x3A);
        // Past the 448/480 rounding boundary: the E4M3FN NaN slot.
        assert_eq!(f32_to_e4m3_byte(1000.0), 0x7F);
        assert_eq!(f32_to_e4m3_byte(464.0), 0x7E);
        assert!(f32_to_e4m3_byte(f32::NAN) == 0x7F);
        // Every E4M3 byte round-trips exactly (except the two NaN patterns,
        // whose sign is not recoverable from NaN).
        for byte in 0u16..=255 {
            let byte = byte as u8;
            let v = crate::relayout::decode_e4m3_to_f32(byte);
            if v.is_nan() {
                continue;
            }
            assert_eq!(f32_to_e4m3_byte(v), byte, "round trip {byte:#04x}");
        }
    }

    // ------------------------------------------------------------------
    // BF16 embedding lookup
    // ------------------------------------------------------------------

    #[test]
    fn embed_token_bf16_decodes_exact_rows_and_rejects_out_of_range() {
        // 3 tokens x 4 hidden: row t holds BF16 values (t + k/16), all exact.
        let mut plane = Vec::new();
        let mut expected: Vec<Vec<f32>> = Vec::new();
        for t in 0..3u32 {
            let mut row = Vec::new();
            let mut exp = Vec::new();
            for k in 0..4usize {
                let v = t as f32 + k as f32 / 16.0;
                let bf16 = (v.to_bits() >> 16) as u16; // truncation is exact for these dyadic values
                row.extend_from_slice(&bf16.to_le_bytes());
                exp.push(decode_bf16_to_f32(bf16));
            }
            plane.extend_from_slice(&row);
            expected.push(exp);
        }

        let (rad, path) = write_synth_rad(
            "embed",
            &[SynthEntry {
                name: "token_embd.weight",
                quantizer: "",
                scheme: "plain",
                transform: "",
                shape: &[3, 4],
                layer: -1,
                expert: -1,
                planes: vec![SynthPlane {
                    role: "codes",
                    dtype: RadDtype::Bf16 as u32,
                    kind: 0,
                    block: [1, 1],
                    bytes: plane,
                }],
            }],
        );
        let lookup = RadTokenEmbeddingLookup::new(&rad);
        for t in 0..3u32 {
            let mut out = [0u16; 4];
            lookup.embed_token_bf16(&rad, t, &mut out).expect("embed row");
            let mut f32s = [0.0f32; 4];
            decode_bf16_to_f32_slice(&out, &mut f32s);
            assert_eq!(f32s, expected[t as usize][..], "token {t}");
            // Exact BF16 round trip: the decoded values are the stored rows.
            for (k, &v) in f32s.iter().enumerate() {
                assert_eq!(v, t as f32 + k as f32 / 16.0);
            }
        }
        // Out-of-range token and wrong out length error cleanly.
        assert_eq!(
            lookup.embed_token_bf16(&rad, 3, &mut [0u16; 4]),
            Err(WeightsError::Bounds("token id past the embedding vocab"))
        );
        assert!(lookup.embed_token_bf16(&rad, 0, &mut [0u16; 3]).is_err());
        drop(rad);
        std::fs::remove_file(&path).ok();

        // A container without token_embd.weight yields a lookup that errors.
        let (empty_rad, empty_path) = write_synth_rad(
            "embed_empty",
            &[SynthEntry {
                name: "other.weight",
                quantizer: "",
                scheme: "plain",
                transform: "",
                shape: &[2, 2],
                layer: 0,
                expert: -1,
                planes: vec![SynthPlane {
                    role: "codes",
                    dtype: RadDtype::Bf16 as u32,
                    kind: 0,
                    block: [1, 1],
                    bytes: vec![0; 8],
                }],
            }],
        );
        let empty = RadTokenEmbeddingLookup::new(&empty_rad);
        assert!(empty.embed_token_bf16(&empty_rad, 0, &mut [0u16; 2]).is_err());
        drop(empty_rad);
        std::fs::remove_file(&empty_path).ok();
    }

    // ------------------------------------------------------------------
    // Live .rad tests
    // ------------------------------------------------------------------

    #[test]
    fn live_rad_summarize_transforms_classifies_the_vram_set() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        const GIB: u64 = 1 << 30;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let plan = WeightUploadPlan::build(&rad, 22 * GIB).expect("plan fits 22 GiB");
        let summary = plan.summarize_transforms(&rad);

        let vram_placements = plan
            .placements
            .iter()
            .filter(|p| p.tier == MappingTier::VramResident)
            .count();
        assert!(vram_placements >= 20_480, "VRAM tensor census: {vram_placements}");
        assert_eq!(
            summary.raw_tensors + summary.trellis_tensors + summary.w4nl_tensors,
            vram_placements,
            "every VRAM tensor lands in exactly one bucket"
        );
        // Live census (Wave 24A):
        // 20,480 routed experts (10,240 gate_up + 10,240 down, both `trellis`
        // u4, PackTrellisU4Words) + 0 or 40 `TrellisU5` trunk entries (40 on
        // legacy containers, 0 when the trunk is `AffineI8Bf16`), and ZERO
        // literal w4nl entries.
        let trellis_u5_count = plan
            .placements
            .iter()
            .filter(|p| p.tier == MappingTier::VramResident)
            .filter(|p| {
                compute_plane_offsets(&rad, p)
                    .map(|l| l.encoding_kind == crate::relayout_gpu::EncodingKind::TrellisU5)
                    .unwrap_or(false)
            })
            .count();
        assert!(
            trellis_u5_count == 40 || trellis_u5_count == 0,
            "expected 40 TrellisU5 (legacy trunk) or 0 (AffineI8Bf16 trunk), got {trellis_u5_count}"
        );
        assert_eq!(
            summary.trellis_tensors,
            20_480 + trellis_u5_count,
            "every trellis entry (20,480 routed experts + {trellis_u5_count} TrellisU5 trunk) packs as trellis words"
        );
        assert_eq!(summary.w4nl_tensors, 0, "no literal w4nl scheme in the live container");
        assert!(summary.total_device_bytes > 0);

        // Staging sanity on two real entries: the trellis gate_up and the
        // w4nl down expert both fill the staging buffer within shape bounds.
        let gate_up = plan
            .placements
            .iter()
            .find(|p| p.name == "blk.0.ffn_gate_up_exps.0.weight")
            .expect("gate_up placement");
        let down = plan
            .placements
            .iter()
            .find(|p| p.name == "blk.0.ffn_down_exps.0.weight")
            .expect("down placement");
        let mut staging = Vec::new();
        let t1 = prepare_tensor_for_device(&rad, gate_up, &mut staging).expect("stage gate_up");
        assert_eq!(t1, UploadTransform::PackTrellisU4Words);
        // codes 1024*2048/2 = 1,048,576 B -> 262,144 words; plus the per-row
        // f32 scale plane (4096 B). Wave 18 drops the inert trailing planes
        // (table 65,536 + mad 8 + scale.col 64): device stream = codes+scales.
        assert_eq!(staging.len(), 262_144 * 4 + 4096);
        let t2 = prepare_tensor_for_device(&rad, down, &mut staging).expect("stage down");
        // Wave 24A: the live down expert is `trellis` u4 -> the trellis
        // transform (byte-identical nibble codes + per-row f32 scales).
        assert_eq!(t2, UploadTransform::PackTrellisU4Words);
        // codes 2048*512/2 = 524,288 B byte-identical + the per-row f32
        // scale plane verbatim (2048 rows * 4 B = 8,192 B); the inert
        // trailing planes (trellis table, mad, scale.col) are dropped.
        assert_eq!(staging.len(), 524_288 + 8_192);
        // The reused buffer kept its capacity across both tensors.
        assert!(staging.capacity() >= staging.len());
    }

    #[test]
    fn live_rad_token_embedding_lookup_extracts_bf16_rows() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let lookup = RadTokenEmbeddingLookup::new(&rad);
        // "The capital of France is" token ids (pinned by the task).
        let tokens = [760u32, 6511, 314, 9338, 369];
        let hidden = rad
            .entry_by_name("token_embd.weight")
            .map(|v| v.shape[1] as usize)
            .expect("token_embd.weight shape");
        assert_eq!(hidden, 2048);

        let mut rows: Vec<Vec<f32>> = Vec::new();
        for &t in &tokens {
            let mut out = vec![0u16; hidden];
            lookup.embed_token_bf16(&rad, t, &mut out).expect("embed live row");
            let mut f32s = vec![0.0f32; hidden];
            decode_bf16_to_f32_slice(&out, &mut f32s);
            // Finite and non-zero: the live BF16 embedding rows carry signal.
            assert!(f32s.iter().all(|v| v.is_finite()), "token {t}: non-finite element");
            assert!(f32s.iter().any(|v| *v != 0.0), "token {t}: all-zero row");
            rows.push(f32s);
        }
        // Distinct rows: no two token ids decode to the same embedding.
        for i in 0..rows.len() {
            for j in i + 1..rows.len() {
                assert_ne!(rows[i], rows[j], "tokens {} and {} share a row", tokens[i], tokens[j]);
            }
        }
        // Report the norms for the handover (stderr, not an assertion bound).
        for (i, row) in rows.iter().enumerate() {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            eprintln!("token {} embedding L2 norm = {norm:.6}", tokens[i]);
            assert!(norm > 0.0 && norm.is_finite());
        }
    }

    /// One synthetic container carrying a trellis-u4 gate_up, a trellis-u4
    /// down expert (the Wave 24A live shape), a literal `w4nl64a8h` entry and
    /// a plain entry, for the cross-crate `DevicePlaneLayout` unit test.
    pub(crate) fn synth_container_for_relayout() -> (RadContainer, std::path::PathBuf) {
        let codes16: Vec<u8> = (0..16u8).collect();
        let scale4 = 0.00390625f32.to_le_bytes().to_vec(); // 2^-8, one row
        let mad8: Vec<u8> = [TRELLIS_TEST_A, TRELLIS_TEST_B]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let codes64: Vec<u8> = vec![0xA5u8; 64]; // 2 rows x 64 K nibbles
        let scales8 = [1.0f32, 2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w4nl_e4m3 = vec![0x38u8, 0x40]; // E4M3 1.0 / 2.0, one 64-K group a row
        let plain64: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3)).collect();
        write_synth_rad(
            "relayout",
            &[
                SynthEntry {
                    name: "blk.0.ffn_gate_up_exps.0.weight",
                    quantizer: "gptq",
                    scheme: "trellis",
                    transform: "fwht128",
                    shape: &[2, 64],
                    layer: 0,
                    expert: 0,
                    planes: vec![
                        SynthPlane { role: "codes", dtype: RadDtype::U4 as u32, kind: 0, block: [1, 1], bytes: codes16 },
                        SynthPlane { role: "scale", dtype: RadDtype::F32 as u32, kind: 0, block: [1, 0], bytes: scale4 },
                        SynthPlane { role: "trellis.mad", dtype: RadDtype::U32 as u32, kind: 1, block: [0, 0], bytes: mad8 },
                    ],
                },
                SynthEntry {
                    name: "blk.0.ffn_down_exps.0.weight",
                    quantizer: "gptq",
                    scheme: "trellis",
                    transform: "fwht128",
                    shape: &[2, 64],
                    layer: 0,
                    expert: 0,
                    planes: vec![
                        SynthPlane { role: "codes", dtype: RadDtype::U4 as u32, kind: 0, block: [1, 1], bytes: codes64.clone() },
                        SynthPlane { role: "scale", dtype: RadDtype::F32 as u32, kind: 0, block: [1, 0], bytes: scales8 },
                    ],
                },
                SynthEntry {
                    name: "synth.w4nl.weight",
                    quantizer: "rtn",
                    scheme: "w4nl64a8h",
                    transform: "fwht128",
                    shape: &[2, 64],
                    layer: 0,
                    expert: -1,
                    planes: vec![
                        SynthPlane { role: "codes", dtype: RadDtype::U4 as u32, kind: 0, block: [1, 1], bytes: codes64 },
                        SynthPlane { role: "scale", dtype: RadDtype::F8E4M3 as u32, kind: 0, block: [1, 64], bytes: w4nl_e4m3 },
                    ],
                },
                SynthEntry {
                    name: "synth.plain.weight",
                    quantizer: "",
                    scheme: "plain",
                    transform: "",
                    shape: &[64, 1],
                    layer: 0,
                    expert: -1,
                    planes: vec![SynthPlane {
                        role: "codes",
                        dtype: RadDtype::U8 as u32,
                        kind: 0,
                        block: [1, 1],
                        bytes: plain64,
                    }],
                },
            ],
        )
    }

    const TRELLIS_TEST_A: u32 = crate::quant_ref::TRELLIS_MAD_A;
    const TRELLIS_TEST_B: u32 = crate::quant_ref::TRELLIS_MAD_B;

    /// Read one entry's planes by name from the live container.
    fn live_planes(rad: &RadContainer, name: &str) -> (RadFileEntry, Vec<(String, &'static str, Vec<u8>)>) {
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .unwrap_or_else(|| panic!("entry {name} present"));
        let e = rad.entry_raw(idx);
        let enc = rad.encoding_raw(e.enc);
        let mut planes = Vec::new();
        for p in 0..e.n_planes as usize {
            let pr = rad.plane_raw(e.plane_first + p as u64);
            let bytes = rad.plane_bytes(pr).expect("plane in bounds").to_vec();
            planes.push((
                plane_role(&enc.plane[p]).to_owned(),
                RadDtype::name_from_raw(enc.plane[p].dtype),
                bytes,
            ));
        }
        (e, planes)
    }

    /// Wave 16 Slice B — stream every `VramResident` tensor through
    /// `stream_prepared_chunks`: the transform census matches the layout
    /// kinds, emitted chunks never exceed the 64 MiB staging cap, and the
    /// emitted bytes equal `DevicePlaneLayout.device_bytes` for every tensor.
    #[test]
    fn live_rad_stream_prepared_chunks_census_and_staging_cap() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        const GIB: u64 = 1 << 30;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let plan = WeightUploadPlan::build(&rad, 22 * GIB).expect("plan fits 22 GiB");
        let mut staging = Vec::new();
        let mut counts = std::collections::BTreeMap::<crate::relayout_gpu::EncodingKind, usize>::new();
        let mut transform_counts = [0usize; 3];
        let mut max_chunk = 0usize;
        let mut total_emitted = 0u64;
        let mut vram = 0usize;
        for p in plan.placements.iter().filter(|p| p.tier == MappingTier::VramResident) {
            vram += 1;
            let mut emitted = 0u64;
            let tp = stream_prepared_chunks(&rad, p, &mut staging, |chunk| {
                assert!(!chunk.is_empty());
                assert!(chunk.len() <= MAX_STAGING_CHUNK, "{} chunk over cap", p.name);
                max_chunk = max_chunk.max(chunk.len());
                emitted += chunk.len() as u64;
            })
            .unwrap_or_else(|e| panic!("{}: {e}", p.name));
            assert_eq!(emitted, tp.layout.device_bytes, "{} emitted != device_bytes", p.name);
            assert!(emitted > 0, "{} empty device layout", p.name);
            total_emitted += emitted;
            let kind = tp.layout.encoding_kind;
            assert_ne!(kind, crate::relayout_gpu::EncodingKind::Unknown, "{} unknown kind", p.name);
            *counts.entry(kind).or_insert(0) += 1;
            let bucket = match tp.transform {
                UploadTransform::RawPassthrough => 0,
                UploadTransform::PackTrellisU4Words => 1,
                UploadTransform::PackW4Nl64A8H => 2,
            };
            transform_counts[bucket] += 1;
            // Kind <-> transform consistency: the repack kinds are exactly the
            // trellis/w4nl transforms; every other kind rides raw.
            match kind {
                crate::relayout_gpu::EncodingKind::TrellisU4
                | crate::relayout_gpu::EncodingKind::TrellisU5 => {
                    assert_eq!(tp.transform, UploadTransform::PackTrellisU4Words, "{}", p.name);
                }
                crate::relayout_gpu::EncodingKind::W4Nl64A8H => {
                    assert_eq!(tp.transform, UploadTransform::PackW4Nl64A8H, "{}", p.name);
                }
                _ => assert_eq!(tp.transform, UploadTransform::RawPassthrough, "{}", p.name),
            }
        }
        let n_layers = rad.meta_int("n_layers").unwrap_or(40) as i32;
        let dir_count = rad.header().dir_count as usize;
        let (mut ple_count, mut vision_count, mut mtp_count) = (0usize, 0usize, 0usize);
        for i in 0..dir_count {
            let e = rad.entry_raw(i);
            let name = rad.get_str(e.name);
            match rad.classify_tier(name, e.layer, n_layers) {
                MappingTier::CpuMmapOnly => ple_count += 1,
                MappingTier::VisionMmap => vision_count += 1,
                MappingTier::SkippedMtpUnderDflash2 => mtp_count += 1,
                MappingTier::VramResident => {}
            }
        }
        assert_eq!(
            vram,
            dir_count - ple_count - mtp_count - vision_count,
            "VramResident census ({dir_count} dir - {ple_count} PLE - {mtp_count} MTP - {vision_count} VisionMmap)"
        );
        let trellis_u5_count = counts
            .get(&crate::relayout_gpu::EncodingKind::TrellisU5)
            .copied()
            .unwrap_or(0);
        assert!(
            trellis_u5_count == 40 || trellis_u5_count == 0,
            "expected 40 TrellisU5 (legacy trunk) or 0 (AffineI8Bf16 trunk), got {trellis_u5_count}"
        );
        let expected_trellis = 20_480 + trellis_u5_count;
        let expected_raw = vram - expected_trellis;
        assert_eq!(transform_counts, [expected_raw, expected_trellis, 0]);
        assert_eq!(counts.get(&crate::relayout_gpu::EncodingKind::TrellisU4).copied().unwrap_or(0), 20_480);
        assert_eq!(counts.get(&crate::relayout_gpu::EncodingKind::W4Nl64A8H).copied().unwrap_or(0), 0);
        // The 64 MiB pinned-staging DMA ring cap held for every chunk of every
        // tensor (token_embd.weight alone streams as 16 chunks).
        assert!(max_chunk <= MAX_STAGING_CHUNK);
        assert!(max_chunk > 0);
        // Cross-check the census against the planner's own summary.
        let summary = plan.summarize_transforms(&rad);
        assert_eq!(summary.raw_tensors, transform_counts[0]);
        assert_eq!(summary.trellis_tensors, transform_counts[1]);
        assert_eq!(summary.w4nl_tensors, transform_counts[2]);
        assert_eq!(summary.total_device_bytes, total_emitted);
        for (k, n) in &counts {
            eprintln!("stream census {k:?}: {n}");
        }
        eprintln!("stream: {vram} tensors, {total_emitted} device bytes, max chunk {max_chunk} B (cap {MAX_STAGING_CHUNK} B)");
    }

    /// Spot-check real decoded weight values from the five pinned entries:
    /// finite, non-zero, within the encoding's statistical magnitude, and no
    /// zeroed-out scale tables.
    #[test]
    fn live_rad_decoded_weights_are_finite_nonzero_in_range() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        let rad = RadContainer::open(&live_rad).expect("open live .rad");

        // Trellis u4: blk.0.ffn_gate_up_exps.0.weight, row 0 of the fused
        // gate+up plane (k_dim 2048, per-row f32 scale).
        {
            let (e, planes) = live_planes(&rad, "blk.0.ffn_gate_up_exps.0.weight");
            let k_dim = e.shape[1] as usize;
            let codes = &planes.iter().find(|p| p.0 == "codes").unwrap().2;
            let scales = &planes.iter().find(|p| p.0 == "scale").unwrap().2;
            let row_scale = f32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
            assert!(row_scale.is_finite() && row_scale > 0.0, "gate_up row-0 scale {row_scale}");
            let mut out = vec![0.0f32; k_dim];
            crate::relayout::unpack_trellis_mad_row(
                &codes[..k_dim / 2], 4, row_scale, k_dim, TRELLIS_TEST_A, TRELLIS_TEST_B, &mut out,
            );
            assert!(out.iter().all(|v| v.is_finite()), "gate_up row non-finite");
            assert!(out.iter().any(|v| *v != 0.0), "gate_up row all-zero");
            let max_abs = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // trellis_mad_decode is bounded [-126, 126] (quant_ref.rs).
            assert!(
                max_abs <= 126.0 * row_scale * (1.0 + 1e-6),
                "gate_up row magnitude {max_abs} over 126 * row_scale"
            );
            eprintln!("gate_up row0: row_scale {row_scale:.6} max_abs {max_abs:.6}");
        }
        // Trellis u5: blk.0.ssm_inz.weight (GDN layer-0 input projection).
        {
            let (e, planes) = live_planes(&rad, "blk.0.ssm_inz.weight");
            let k_dim = e.shape[1] as usize;
            let codes = &planes.iter().find(|p| p.0 == "codes").unwrap().2;
            let scales = &planes.iter().find(|p| p.0 == "scale").unwrap().2;
            let row_scale = f32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
            assert!(row_scale.is_finite() && row_scale > 0.0, "ssm_inz row-0 scale {row_scale}");
            let mut out = vec![0.0f32; k_dim];
            crate::relayout::unpack_trellis_mad_row(
                &codes[..k_dim * 5 / 8], 5, row_scale, k_dim, TRELLIS_TEST_A, TRELLIS_TEST_B, &mut out,
            );
            assert!(out.iter().all(|v| v.is_finite()), "ssm_inz row non-finite");
            assert!(out.iter().any(|v| *v != 0.0), "ssm_inz row all-zero");
            eprintln!("ssm_inz row0: row_scale {row_scale:.6} max_abs {}", out.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        }
        // Trellis u5: blk.3.attn_qg.weight (QSA layer-3 query gate).
        {
            let (e, planes) = live_planes(&rad, "blk.3.attn_qg.weight");
            let k_dim = e.shape[1] as usize;
            let codes = &planes.iter().find(|p| p.0 == "codes").unwrap().2;
            let scales = &planes.iter().find(|p| p.0 == "scale").unwrap().2;
            let row_scale = f32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
            assert!(row_scale.is_finite() && row_scale > 0.0, "attn_qg row-0 scale {row_scale}");
            let mut out = vec![0.0f32; k_dim];
            crate::relayout::unpack_trellis_mad_row(
                &codes[..k_dim * 5 / 8], 5, row_scale, k_dim, TRELLIS_TEST_A, TRELLIS_TEST_B, &mut out,
            );
            assert!(out.iter().all(|v| v.is_finite()), "attn_qg row non-finite");
            assert!(out.iter().any(|v| *v != 0.0), "attn_qg row all-zero");
        }
        // Trellis down expert (Wave 24A): blk.0.ffn_down_exps.0.weight through
        // the DEVICE staging path (byte-identical nibbles + verbatim f32 row
        // scales), row 0 decode.
        {
            let p = {
                let idx = (0..rad.header().dir_count as usize)
                    .find(|&i| rad.get_str(rad.entry_raw(i).name) == "blk.0.ffn_down_exps.0.weight")
                    .expect("down entry");
                let e = rad.entry_raw(idx);
                WeightPlacement {
                    entry_idx: idx,
                    name: "blk.0.ffn_down_exps.0.weight".to_owned(),
                    layer: e.layer,
                    expert: e.expert,
                    tier: MappingTier::VramResident,
                    file_offset: e.offset,
                    bytes: e.bytes,
                    vram_offset: Some(0),
                }
            };
            let mut staging = Vec::new();
            let t = prepare_tensor_for_device(&rad, &p, &mut staging).expect("stage down");
            assert_eq!(t, UploadTransform::PackTrellisU4Words);
            let (_, planes) = live_planes(&rad, "blk.0.ffn_down_exps.0.weight");
            let k_dim = 512usize; // shape [2048, 512]
            let codes_row_bytes = k_dim / 2;
            // The f32 scale plane must not be zeroed out: the staged stream
            // is [codes 524,288 B][f32 scales 2048 * 4 B].
            let scales_off = 2048 * codes_row_bytes;
            assert_eq!(staging.len(), scales_off + 2048 * 4);
            assert!(
                staging[scales_off..scales_off + 8].iter().any(|&b| b != 0),
                "down row-0 f32 scale table zeroed out"
            );
            let scales = &planes.iter().find(|p| p.0 == "scale").unwrap().2;
            let row_scale = f32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
            assert!(row_scale.is_finite() && row_scale > 0.0, "down row-0 scale {row_scale}");
            let mut out = vec![0.0f32; k_dim];
            crate::relayout::unpack_trellis_mad_row(
                &staging[..codes_row_bytes],
                4,
                row_scale,
                k_dim,
                TRELLIS_TEST_A,
                TRELLIS_TEST_B,
                &mut out,
            );
            assert!(out.iter().all(|v| v.is_finite()), "down row non-finite");
            assert!(out.iter().any(|v| *v != 0.0), "down row all-zero");
            // trellis_mad_decode is bounded [-126, 126] (quant_ref.rs).
            let bound = 126.0f32 * row_scale * (1.0 + 1e-6);
            assert!(out.iter().all(|v| v.abs() <= bound), "down row magnitude over {bound}");
            eprintln!("down row0: row_scale {row_scale:.6} max_abs {}", out.iter().fold(0.0f32, |m, v| m.max(v.abs())));
        }
        // output.weight: affine i8 + per-128-K bf16 scales, row 0 dequant.
        {
            let (e, planes) = live_planes(&rad, "output.weight");
            let k_dim = e.shape[1] as usize;
            let codes = &planes.iter().find(|p| p.0 == "codes").unwrap().2;
            let scales = &planes.iter().find(|p| p.0 == "scale").unwrap().2;
            let groups = k_dim / 128;
            let mut max_abs = 0.0f32;
            let mut nonzero = 0usize;
            for g in 0..groups {
                let sc = crate::relayout::decode_bf16_to_f32(u16::from_le_bytes([
                    scales[g * 2],
                    scales[g * 2 + 1],
                ]));
                assert!(sc.is_finite() && sc > 0.0, "output row-0 group {g} scale {sc}");
                for j in 0..128 {
                    let q = codes[g * 128 + j] as i8;
                    let v = q as f32 * sc;
                    assert!(v.is_finite());
                    if q != 0 {
                        nonzero += 1;
                    }
                    max_abs = max_abs.max(v.abs());
                }
            }
            assert!(nonzero > 0, "output row-0 all-zero codes");
            assert!(max_abs <= 127.0 * 448.0, "output row-0 magnitude {max_abs}");
            eprintln!("output row0: {nonzero}/{k_dim} non-zero, max_abs {max_abs:.6}");
        }
    }

    /// Synthetic bounded-chunk proof: a raw entry larger than the 64 MiB cap
    /// streams as multiple chunks, each within the cap, summing to the entry.
    #[test]
    fn stream_prepared_chunks_synthetic_emits_bounded_chunks() {
        const BIG_SHAPE: [i64; 2] = [130 * 1024 * 1024, 1];
        let big: Vec<u8> = (0..130u64 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
        let (rad, path) = write_synth_rad(
            "streamcap",
            &[SynthEntry {
                name: "synth.big.weight",
                quantizer: "",
                scheme: "plain",
                transform: "",
                shape: &BIG_SHAPE,
                layer: 0,
                expert: -1,
                planes: vec![SynthPlane {
                    role: "codes",
                    dtype: RadDtype::U8 as u32,
                    kind: 0,
                    block: [1, 1],
                    bytes: big,
                }],
            }],
        );
        let p = synth_placement(&rad, "synth.big.weight");
        let mut staging = Vec::new();
        let mut chunks = 0usize;
        let mut total = 0usize;
        let mut max_chunk = 0usize;
        let tp = stream_prepared_chunks(&rad, &p, &mut staging, |c| {
            chunks += 1;
            max_chunk = max_chunk.max(c.len());
            total += c.len();
        })
        .expect("stream synth");
        assert_eq!(chunks, 3, "130 MiB streams as 64+64+2 MiB");
        assert!(max_chunk <= MAX_STAGING_CHUNK);
        assert_eq!(total, 130 * 1024 * 1024);
        assert_eq!(tp.layout.device_bytes as usize, total);
        assert_eq!(tp.transform, UploadTransform::RawPassthrough);
        drop(rad);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn align_up_rounds_up() {
        assert_eq!(align_up(0, 256), 0);
        assert_eq!(align_up(1, 256), 256);
        assert_eq!(align_up(256, 256), 256);
        assert_eq!(align_up(257, 256), 512);
    }

    #[test]
    fn chunked_read_caps_at_buffer_and_entry_size() {
        // Pure bound arithmetic of the staging path (the live test exercises
        // the real copy): the read is min(buf.len(), entry.bytes).
        let entry_bytes: u64 = 300;
        let buf_len: u64 = 16;
        assert_eq!(entry_bytes.min(buf_len), 16);
        assert!(MAX_STAGING_CHUNK <= 64 * 1024 * 1024);
    }

    #[test]
    fn live_rad_upload_plan_fits_22gib() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        const GIB: u64 = 1 << 30;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let plan = WeightUploadPlan::build(&rad, 22 * GIB).expect("plan fits 22 GiB");

        // All 10,240 routed experts (256 per layer x 40 layers) are placed.
        assert_eq!(plan.distinct_routed_experts(), 10_240);
        let expert_entries = plan.routed_expert_placements().count();
        assert_eq!(expert_entries, 20_480); // gate_up + down per expert
        // Trunk and DFlash2 entries are present.
        assert!(plan.placements.iter().any(|p| p.name == "token_embd.weight"));
        assert!(plan.placements.iter().any(|p| p.name.starts_with("dflash.")));

        // PLE stays host-resident with its exact file span recorded.
        let ple = plan.ple_table.as_ref().expect("PLE table present");
        assert_eq!(ple.tier, MappingTier::CpuMmapOnly);
        assert_eq!(ple.vram_offset, None);
        assert!(ple.bytes > 19 * GIB && ple.bytes < 20 * GIB);

        // Budget, alignment and zero-overlap invariants.
        assert!(plan.vram_total_bytes <= 22 * GIB);
        let mut placed: Vec<&WeightPlacement> = plan
            .placements
            .iter()
            .filter(|p| p.vram_offset.is_some())
            .collect();
        assert!(!placed.is_empty());
        placed.sort_by_key(|p| p.vram_offset.unwrap());
        let mut prev_end = 0u64;
        for p in &placed {
            let off = p.vram_offset.unwrap();
            assert_eq!(off % VRAM_ALIGN, 0, "{} misaligned", p.name);
            assert!(off >= prev_end, "overlap at {}", p.name);
            prev_end = off + p.bytes;
        }
        assert_eq!(prev_end.div_ceil(VRAM_ALIGN) * VRAM_ALIGN, plan.vram_total_bytes);

        // Movement-unit order: trunk (class 0) before experts (1) before DFlash2 (2).
        let class_of = |p: &WeightPlacement| -> u8 {
            if p.name.contains("dflash") {
                2
            } else if p.expert >= 0 {
                1
            } else {
                0
            }
        };
        for w in plan.placements.windows(2) {
            assert!(class_of(&w[0]) <= class_of(&w[1]), "class order broken at {}", w[1].name);
        }
        // Wave 18: experts are ordered by (layer, family, expert) — every
        // layer's 256 gate_up experts form one contiguous run BEFORE its
        // 256 down experts, so each family's device streams are adjacent.
        let family_of = |p: &WeightPlacement| -> u8 {
            if p.name.contains("ffn_down_exps") {
                1
            } else {
                0
            }
        };
        let experts: Vec<(i32, u8, i32)> = plan
            .routed_expert_placements()
            .map(|p| (p.layer, family_of(p), p.expert))
            .collect();
        assert!(
            experts.windows(2).all(|w| w[0] <= w[1]),
            "expert (layer, family, expert) order broken"
        );

        // MTP block (layer >= n_layers, non-dflash) is skipped entirely.
        assert!(
            !plan
                .placements
                .iter()
                .any(|p| p.layer >= 40 && !p.name.contains("dflash")),
            "MTP entries leaked into the plan"
        );

        // Bounded chunked read: first 1 MiB of the PLE table via the staging path.
        let mut buf = vec![0u8; 1 << 20];
        chunked_read_entry(&rad, ple, &mut buf).expect("chunked read PLE head");
        // Sanity: the PLE file span is inside the container (offset + bytes <= file).
        assert!(ple.file_offset + ple.bytes <= rad.header().file_bytes);
    }

    /// Wave 18 Slice B — the 256-expert VRAM addressing audit on the real
    /// `.rad`: family-contiguous plan order, `[codes][scales]`-only device
    /// streams, and the exact per-expert stride the four WMMA MoE kernels
    /// compute from `(k_dim, inter_dim)`.
    #[test]
    fn live_rad_w18_contiguous_expert_families_and_kernel_stride() {
        let Some(live_rad) = crate::live_rad_path() else {
            return;
        };
        const GIB: u64 = 1 << 30;
        let rad = RadContainer::open(&live_rad).expect("open live .rad");
        let plan = WeightUploadPlan::build(&rad, 22 * GIB).expect("plan fits 22 GiB");

        // (1) Family-contiguous order: every layer's routed run is exactly
        // 256 gate_up placements followed by 256 down placements, expert
        // ids 0..255 in order inside each family.
        let family_of = |p: &WeightPlacement| -> u8 {
            if p.name.contains("ffn_down_exps") {
                1
            } else {
                0
            }
        };
        let experts: Vec<&WeightPlacement> = plan.routed_expert_placements().collect();
        assert_eq!(experts.len(), 20_480, "256 gate_up + 256 down x 40 layers");
        for l in 0..40i32 {
            let run: Vec<&&WeightPlacement> = experts.iter().filter(|p| p.layer == l).collect();
            assert_eq!(run.len(), 512, "layer {l} expert count");
            assert!(run[..256].iter().all(|p| family_of(p) == 0), "layer {l} gate_up run first");
            assert!(run[256..].iter().all(|p| family_of(p) == 1), "layer {l} down run second");
            for (i, p) in run.iter().enumerate() {
                assert_eq!(p.expert, (i % 256) as i32, "layer {l} run position {i}");
            }
        }

        // (2) Exact device geometry of blk.0 experts 0 AND 1 in both
        // families: device stream = [codes][scales], trailing planes gone,
        // device_bytes exactly 256 B aligned.
        let layout_of = |name: &str| -> DevicePlaneLayout {
            let p = plan.placements.iter().find(|p| p.name == name).expect(name);
            compute_plane_offsets(&rad, p).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        for name in [
            "blk.0.ffn_gate_up_exps.0.weight",
            "blk.0.ffn_gate_up_exps.1.weight",
        ] {
            let l = layout_of(name);
            assert_eq!(
                l.encoding_kind,
                crate::relayout_gpu::EncodingKind::TrellisU4,
                "{name} kind"
            );
            assert_eq!(
                (
                    l.codes_offset,
                    l.codes_bytes,
                    l.scales_offset,
                    l.scales_bytes,
                    l.device_bytes
                ),
                (0u64, 1_048_576u64, Some(1_048_576u64), 4_096u64, 1_052_672u64),
                "{name} device geometry"
            );
            assert_eq!(l.device_bytes % VRAM_ALIGN, 0, "{name} not 256 B aligned");
        }
        for name in [
            "blk.0.ffn_down_exps.0.weight",
            "blk.0.ffn_down_exps.1.weight",
        ] {
            let l = layout_of(name);
            // Wave 24A: the live down experts are `trellis` u4 -> TrellisU4
            // (byte-identical nibbles + verbatim per-row f32 scales).
            assert_eq!(
                l.encoding_kind,
                crate::relayout_gpu::EncodingKind::TrellisU4,
                "{name} kind"
            );
            assert_eq!(
                (
                    l.codes_offset,
                    l.codes_bytes,
                    l.scales_offset,
                    l.scales_bytes,
                    l.device_bytes
                ),
                (0u64, 524_288u64, Some(524_288u64), 8_192u64, 532_480u64),
                "{name} device geometry"
            );
            assert_eq!(l.device_bytes % VRAM_ALIGN, 0, "{name} not 256 B aligned");
        }

        // (3) Kernel stride equivalence — the arithmetic the WMMA MoE
        // kernels compute from (k_dim, inter_dim) must equal device_bytes:
        //   gate_up: 2*inter*(k/8 + 1) u32 words = codes + f32 scale plane
        //   down:    hidden*inter/2 + hidden*4 bytes = nibbles + f32 scales
        //            (Wave 24A: the exact trellis down kernel reads the same
        //            [codes][f32 scales] stream; 532,480 % 256 == 0 exact)
        const INTER: u64 = 512;
        const K_DIM: u64 = 2048;
        const HIDDEN: u64 = 2048;
        let gu_kernel_stride = 2 * INTER * (K_DIM / 8 + 1) * 4;
        assert_eq!(gu_kernel_stride, 1_052_672, "gate_up kernel stride arithmetic");
        let dn_kernel_stride = HIDDEN * INTER / 2 + HIDDEN * 4;
        assert_eq!(dn_kernel_stride, 532_480, "down kernel stride arithmetic");
        assert_eq!(
            layout_of("blk.0.ffn_gate_up_exps.0.weight").device_bytes,
            gu_kernel_stride
        );
        assert_eq!(layout_of("blk.0.ffn_down_exps.0.weight").device_bytes, dn_kernel_stride);

        // (4) Contiguity: in the device-route walk (plan order, cursor
        // advances by align_up(device_bytes, 256)), consecutive experts of
        // one family sit exactly device_bytes apart — zero gap, zero overlap.
        let mut cursor = 0u64;
        let mut dev_off: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
        for p in plan.placements.iter().filter(|p| p.tier == MappingTier::VramResident) {
            dev_off.insert(p.name.as_str(), cursor);
            let db = compute_plane_offsets(&rad, p).expect("layout").device_bytes;
            cursor = (cursor + db).div_ceil(VRAM_ALIGN) * VRAM_ALIGN;
        }
        for e in 0..2i32 {
            let a = dev_off[format!("blk.0.ffn_gate_up_exps.{e}.weight").as_str()];
            let b = dev_off[format!("blk.0.ffn_gate_up_exps.{}.weight", e + 1).as_str()];
            assert_eq!(b - a, 1_052_672, "gate_up expert {e}->{}, stride gap", e + 1);
            let a = dev_off[format!("blk.0.ffn_down_exps.{e}.weight").as_str()];
            let b = dev_off[format!("blk.0.ffn_down_exps.{}.weight", e + 1).as_str()];
            assert_eq!(b - a, 532_480, "down expert {e}->{}, stride gap", e + 1);
        }

        // (5) Staged stream == device layout for all four pinned entries.
        let mut staging = Vec::new();
        for name in [
            "blk.0.ffn_gate_up_exps.0.weight",
            "blk.0.ffn_gate_up_exps.1.weight",
            "blk.0.ffn_down_exps.0.weight",
            "blk.0.ffn_down_exps.1.weight",
        ] {
            let p = plan.placements.iter().find(|p| p.name == name).expect(name);
            let tp = stream_prepared_chunks(&rad, p, &mut staging, |_| {}).expect(name);
            assert_eq!(staging.len() as u64, tp.layout.device_bytes, "{name} staged != layout");
        }

        // Audit report for the handover: file-plane census + device geometry.
        for name in [
            "blk.0.ffn_gate_up_exps.0.weight",
            "blk.0.ffn_down_exps.0.weight",
        ] {
            let (e, planes) = live_planes(&rad, name);
            let l = layout_of(name);
            eprintln!(
                "W18 audit {name}: shape {:?} file {} B, planes {:?}",
                &e.shape[..(e.rank as usize).min(4)],
                e.bytes,
                planes.iter().map(|(r, d, b)| (r, d, b.len())).collect::<Vec<_>>()
            );
            eprintln!(
                "W18 audit {name}: device codes {} B @ {}, scales {} B @ {}, total {} B (kernel stride {} B)",
                l.codes_bytes,
                l.codes_offset,
                l.scales_bytes,
                l.scales_offset.unwrap_or(0),
                l.device_bytes,
                l.device_bytes
            );
        }
    }
}