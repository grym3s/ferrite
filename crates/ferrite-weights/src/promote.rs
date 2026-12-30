//! Ferrite-native `.rad` v2 surgical MoE layer promoter and per-layer
//! quantization-error census.
//!
//! Promotes selected Qwen4-35B-A3B routed MoE expert families
//! (`ffn_down_exps` and/or `ffn_gate_up_exps`) from 4-bit `TrellisU4` to
//! FWHT-128 rotated 8-bit `AffineI8Bf16` directly from BF16 safetensors,
//! preserving all untouched tensors (trunk, DFlash2, PLE n-gram table, vision,
//! vocab, chat template, and metadata) byte-for-byte with zero external tools.

use std::{
    collections::{BTreeSet, HashMap},
    fs::{File, OpenOptions},
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use memmap2::Mmap;
use serde::Serialize;
use thiserror::Error;

use crate::{
    quant_ref::{TRELLIS_MAD_A, TRELLIS_MAD_B, fwht_128_inplace, trellis_mad_decode},
    rad::{
        RadContainer, RadDtype, RadEncoding, RadError, RadFileEntry, RadFilePlane, encoding_scheme,
        encoding_transform, plane_role,
    },
    relayout::decode_bf16_to_f32,
};

const DATA_ALIGN: u64 = 4096;

#[derive(Debug, Error)]
pub enum PromoteError {
    #[error("rad container error: {0}")]
    Rad(#[from] RadError),
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("safetensors parse error: {0}")]
    Safetensors(String),
    #[error("promotion invariant violation: {0}")]
    Invariant(String),
}

/// Round an `f32` value to IEEE-754 `bf16` (round-to-nearest-even, raw `u16`).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        // Preserve NaN / Inf payload safely.
        let mant = bits & 0x007F_FFFF;
        return if mant != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    (bits.wrapping_add(rounding) >> 16) as u16
}

/// Quantize one logical `f32` weight row (`k_dim` multiple of 128) into
/// Ferrite's `AffineI8Bf16` (`fwht128`, symmetric `i8` in `[-127, 127]`,
/// MSE-searched `bf16` scale per 128-K group, carrying the `1/128` involution
/// factor so `dot(H_128 * x, codes * scale) == dot(x, w)`).
pub fn quantize_fwht128_i8_bf16_row(
    w_logical: &[f32],
    out_codes: &mut [i8],
    out_scales_bf16: &mut [u16],
) {
    let k_dim = w_logical.len();
    assert!(
        k_dim % 128 == 0 && out_codes.len() == k_dim && out_scales_bf16.len() == k_dim / 128,
        "quantize_fwht128_i8_bf16_row: bad dimensions for k_dim={k_dim}"
    );
    // Candidate shrink factors for MSE-optimal symmetric clipping (`rule=search`).
    const ALPHAS: [f32; 8] = [1.00, 0.98, 0.96, 0.94, 0.91, 0.88, 0.84, 0.80];

    for (g, chunk) in w_logical.chunks_exact(128).enumerate() {
        let mut rot = [0.0f32; 128];
        rot.copy_from_slice(chunk);
        fwht_128_inplace(&mut rot);
        let mut amax = 0.0f32;
        for v in &mut rot {
            *v *= 1.0 / 128.0;
            amax = amax.max(v.abs());
        }
        if amax == 0.0 || !amax.is_finite() {
            out_scales_bf16[g] = 0;
            out_codes[g * 128..(g + 1) * 128].fill(0);
            continue;
        }

        let mut best_err = f64::INFINITY;
        let mut best_bf16 = f32_to_bf16_rne(amax / 127.0);
        let mut best_scale = decode_bf16_to_f32(best_bf16);

        for &alpha in &ALPHAS {
            let cand_raw = (amax * alpha) / 127.0;
            let cand_bf16 = f32_to_bf16_rne(cand_raw);
            let cand_s = decode_bf16_to_f32(cand_bf16);
            if cand_s <= 0.0 || !cand_s.is_finite() {
                continue;
            }
            let inv_s = 1.0 / cand_s;
            let mut err = 0.0f64;
            for &v in &rot {
                let q = (v * inv_s).clamp(-127.0, 127.0).round_ties_even();
                let d = (q * cand_s - v) as f64;
                err += d * d;
            }
            if err < best_err {
                best_err = err;
                best_bf16 = cand_bf16;
                best_scale = cand_s;
            }
        }

        out_scales_bf16[g] = best_bf16;
        let inv_s = if best_scale > 0.0 {
            1.0 / best_scale
        } else {
            0.0
        };
        let dst = &mut out_codes[g * 128..(g + 1) * 128];
        for (j, &v) in rot.iter().enumerate() {
            dst[j] = (v * inv_s).clamp(-127.0, 127.0).round_ties_even() as i8;
        }
    }
}

/// Decode an `AffineI8Bf16` (`fwht128`) matrix back to logical `f32` weights.
pub fn decode_fwht128_i8_bf16_matrix(
    codes: &[i8],
    scales_bf16: &[u16],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(codes.len(), rows * cols);
    assert_eq!(scales_bf16.len(), rows * (cols / 128));
    let n_groups = cols / 128;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for g in 0..n_groups {
            let s = decode_bf16_to_f32(scales_bf16[r * n_groups + g]);
            let mut buf = [0.0f32; 128];
            let base = r * cols + g * 128;
            for j in 0..128 {
                buf[j] = (codes[base + j] as f32) * s;
            }
            fwht_128_inplace(&mut buf);
            out[base..base + 128].copy_from_slice(&buf);
        }
    }
    out
}

/// Decode a `.rad` `TrellisU4` (`fwht128`) routed expert back to logical `f32` weights.
pub fn decode_trellis_u4_expert_logical(
    rad: &RadContainer,
    entry_idx: usize,
) -> Result<Vec<f32>, PromoteError> {
    let e = rad.entry_raw(entry_idx);
    let enc = rad.encoding_raw(e.enc);
    let rows = e.shape[0] as usize;
    let cols = e.shape[1] as usize;
    let mut codes_plane: Option<RadFilePlane> = None;
    let mut scale_plane: Option<RadFilePlane> = None;
    let mut colf_plane: Option<RadFilePlane> = None;
    let mut tcq_rows = if rows == 1024 { 128usize } else { 256usize };

    for p in 0..e.n_planes as usize {
        let ep = &enc.plane[p];
        let rp = rad.plane_raw(e.plane_first + p as u64);
        match plane_role(ep) {
            "codes" => codes_plane = Some(rp),
            "scale" => scale_plane = Some(rp),
            "scale.col" => colf_plane = Some(rp),
            "trellis" if ep.block[0] > 0 => tcq_rows = ep.block[0] as usize,
            _ => {}
        }
    }
    let codes = rad.plane_bytes(
        codes_plane.ok_or_else(|| PromoteError::Invariant("missing codes plane".to_owned()))?,
    )?;
    let scales_raw = rad.plane_bytes(
        scale_plane.ok_or_else(|| PromoteError::Invariant("missing scale plane".to_owned()))?,
    )?;
    let colf: Option<Vec<f32>> = if let Some(cp) = colf_plane {
        let raw = rad.plane_bytes(cp)?;
        let vals: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if vals.len() == cols / 128 && vals.iter().any(|&v| (v - 1.0).abs() > 1e-6) {
            Some(vals)
        } else {
            None
        }
    } else {
        None
    };

    let row_bytes = cols / 2;
    let mut nibs = vec![0u8; rows * cols];
    for r in 0..rows {
        let src = &codes[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut nibs[r * cols..(r + 1) * cols];
        for k in 0..row_bytes {
            dst[2 * k] = src[k] & 0x0F;
            dst[2 * k + 1] = src[k] >> 4;
        }
    }

    let mut out = vec![0.0f32; rows * cols];
    let n_runs = rows / tcq_rows;
    let n_groups = cols / 128;
    for run in 0..n_runs {
        let run_base = run * tcq_rows;
        for rr in 0..tcq_rows {
            let r0 = run_base + rr;
            let r1 = run_base + (rr + tcq_rows - 1) % tcq_rows;
            let r2 = run_base + (rr + tcq_rows - 2) % tcq_rows;
            let r3 = run_base + (rr + tcq_rows - 3) % tcq_rows;
            let rs = f32::from_le_bytes(
                scales_raw[r0 * 4..r0 * 4 + 4]
                    .try_into()
                    .expect("f32 scale slice"),
            );
            let dst_row = &mut out[r0 * cols..(r0 + 1) * cols];
            for g in 0..n_groups {
                let cf = colf.as_ref().map_or(1.0f32, |v| v[g]);
                let eff_s = rs * cf;
                let mut buf = [0.0f32; 128];
                let col_off = g * 128;
                for j in 0..128 {
                    let k = col_off + j;
                    let st = ((nibs[r3 * cols + k] as u16) << 12)
                        | ((nibs[r2 * cols + k] as u16) << 8)
                        | ((nibs[r1 * cols + k] as u16) << 4)
                        | (nibs[r0 * cols + k] as u16);
                    buf[j] = (trellis_mad_decode(st, TRELLIS_MAD_A, TRELLIS_MAD_B) as f32) * eff_s;
                }
                fwht_128_inplace(&mut buf);
                dst_row[col_off..col_off + 128].copy_from_slice(&buf);
            }
        }
    }
    Ok(out)
}

#[derive(Debug)]
struct ShardInfo {
    mmap: Mmap,
    data_base: usize,
    tensors: HashMap<String, TensorMeta>,
}

#[derive(Debug, Clone)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
}

/// Zero-dependency read-only BF16 safetensors shard reader.
pub struct Bf16SafetensorsStore {
    root: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, ShardInfo>,
}

impl Bf16SafetensorsStore {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PromoteError> {
        let root = dir.as_ref().to_path_buf();
        let index_path = root.join("model.safetensors.index.json");
        let weight_map = if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path).map_err(|source| PromoteError::Io {
                path: index_path.clone(),
                source,
            })?;
            let val: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| PromoteError::Safetensors(format!("index json: {e}")))?;
            let obj = val
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| PromoteError::Safetensors("missing weight_map".to_owned()))?;
            let mut map = HashMap::with_capacity(obj.len());
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_owned());
                }
            }
            map
        } else {
            let single = root.join("model.safetensors");
            if !single.is_file() {
                return Err(PromoteError::Safetensors(format!(
                    "neither model.safetensors.index.json nor model.safetensors found in {}",
                    root.display()
                )));
            }
            let shard = Self::load_shard(&single)?;
            let mut map = HashMap::with_capacity(shard.tensors.len());
            for k in shard.tensors.keys() {
                map.insert(k.clone(), "model.safetensors".to_owned());
            }
            let mut shards = HashMap::new();
            shards.insert("model.safetensors".to_owned(), shard);
            return Ok(Self {
                root,
                weight_map: map,
                shards,
            });
        };

        Ok(Self {
            root,
            weight_map,
            shards: HashMap::new(),
        })
    }

    fn load_shard(path: &Path) -> Result<ShardInfo, PromoteError> {
        let file = File::open(path).map_err(|source| PromoteError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        // Safety: read-only immutable safetensors checkpoint shard.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| PromoteError::Io {
                path: path.to_path_buf(),
                source,
            })?
        };
        if mmap.len() < 8 {
            return Err(PromoteError::Safetensors(
                "shard smaller than 8 bytes".to_owned(),
            ));
        }
        let hlen = u64::from_le_bytes(mmap[0..8].try_into().expect("8-byte header len")) as usize;
        if 8 + hlen > mmap.len() {
            return Err(PromoteError::Safetensors(
                "truncated safetensors header".to_owned(),
            ));
        }
        let val: serde_json::Value = serde_json::from_slice(&mmap[8..8 + hlen])
            .map_err(|e| PromoteError::Safetensors(format!("header json: {e}")))?;
        let obj = val
            .as_object()
            .ok_or_else(|| PromoteError::Safetensors("header is not object".to_owned()))?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|n| n.as_u64().map(|x| x as usize))
                        .collect()
                })
                .unwrap_or_default();
            let start = meta
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .and_then(|a| a.first())
                .and_then(|n| n.as_u64())
                .unwrap_or(0) as usize;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype,
                    shape,
                    start,
                },
            );
        }
        Ok(ShardInfo {
            mmap,
            data_base: 8 + hlen,
            tensors,
        })
    }

    fn ensure_shard(&mut self, fname: &str) -> Result<&ShardInfo, PromoteError> {
        if !self.shards.contains_key(fname) {
            let path = self.root.join(fname);
            let shard = Self::load_shard(&path)?;
            self.shards.insert(fname.to_owned(), shard);
        }
        Ok(self.shards.get(fname).expect("shard loaded"))
    }

    /// Read one expert slice `[expert_idx, rows, cols]` from a 3D BF16 expert tensor.
    pub fn read_expert_bf16(
        &mut self,
        tensor_name: &str,
        expert_idx: usize,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Vec<f32>, PromoteError> {
        let fname = self
            .weight_map
            .get(tensor_name)
            .ok_or_else(|| {
                PromoteError::Safetensors(format!("tensor {tensor_name} missing from weight_map"))
            })?
            .clone();
        let shard = self.ensure_shard(&fname)?;
        let meta = shard.tensors.get(tensor_name).ok_or_else(|| {
            PromoteError::Safetensors(format!("tensor {tensor_name} missing from shard {fname}"))
        })?;
        if meta.dtype != "BF16" {
            return Err(PromoteError::Safetensors(format!(
                "{tensor_name}: expected BF16 dtype, got {}",
                meta.dtype
            )));
        }
        if meta.shape.len() != 3
            || expert_idx >= meta.shape[0]
            || meta.shape[1] != expected_rows
            || meta.shape[2] != expected_cols
        {
            return Err(PromoteError::Safetensors(format!(
                "{tensor_name}: shape {:?} incompatible with expert {expert_idx} [{expected_rows}, {expected_cols}]",
                meta.shape
            )));
        }
        let n_elems = expected_rows * expected_cols;
        let stride_bytes = n_elems * 2;
        let off = shard.data_base + meta.start + expert_idx * stride_bytes;
        if off + stride_bytes > shard.mmap.len() {
            return Err(PromoteError::Safetensors(format!(
                "{tensor_name}[{expert_idx}] out of bounds"
            )));
        }
        let raw = &shard.mmap[off..off + stride_bytes];
        let mut out = Vec::with_capacity(n_elems);
        for pair in raw.chunks_exact(2) {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            out.push(decode_bf16_to_f32(bits));
        }
        Ok(out)
    }
}

/// Find the existing `AffineI8Bf16` (`fwht128`, `codes=i8`, `scale=bf16` group 128)
/// encoding index in a `.rad` v2 container.
pub fn find_affine_i8_fwht128_encoding(rad: &RadContainer) -> Option<u32> {
    let n = rad.header().enc_count as u32;
    for idx in 0..n {
        let enc: RadEncoding = rad.encoding_raw(idx);
        if encoding_scheme(&enc) == "affine"
            && encoding_transform(&enc) == "fwht128"
            && enc.n_planes == 2
        {
            let p0 = &enc.plane[0];
            let p1 = &enc.plane[1];
            if plane_role(p0) == "codes"
                && p0.dtype == RadDtype::I8 as u32
                && plane_role(p1) == "scale"
                && p1.dtype == RadDtype::Bf16 as u32
                && p1.block[0] == 1
                && p1.block[1] == 128
            {
                return Some(idx);
            }
        }
    }
    None
}

/// Per-layer MoE error census row (computed against BF16 safetensors).
#[derive(Clone, Debug, Serialize)]
pub struct LayerCensusRow {
    pub layer: usize,
    pub is_qsa: bool,
    pub gu_mean_rel_l2: f64,
    pub gu_max_rel_l2: f64,
    pub dn_mean_rel_l2: f64,
    pub dn_max_rel_l2: f64,
}

/// Compute relative L2 norm `||a - b||_2 / (||b||_2 + 1e-12)`.
pub fn relative_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    num.sqrt() / (den.sqrt() + 1e-12)
}

/// Run a pure-Rust per-layer MoE quantization error census across all layers.
pub fn census_rad_moe_vs_bf16(
    rad: &RadContainer,
    bf16_dir: impl AsRef<Path>,
    expert_stride: usize,
) -> Result<Vec<LayerCensusRow>, PromoteError> {
    let mut store = Bf16SafetensorsStore::open(bf16_dir)?;
    let n_layers = rad.meta_int("n_layers").unwrap_or(40) as usize;
    let n_experts = rad.meta_int("n_expert").unwrap_or(256) as usize;
    let step = expert_stride.max(1);

    let mut name_to_idx: HashMap<String, usize> =
        HashMap::with_capacity(rad.header().dir_count as usize);
    for i in 0..rad.header().dir_count as usize {
        let e = rad.entry_raw(i);
        name_to_idx.insert(rad.get_str(e.name).to_owned(), i);
    }

    let mut out = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let gu_hf = format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj");
        let dn_hf = format!("model.language_model.layers.{l}.mlp.experts.down_proj");
        let mut gu_sum = 0.0f64;
        let mut gu_max = 0.0f64;
        let mut dn_sum = 0.0f64;
        let mut dn_max = 0.0f64;
        let mut cnt = 0usize;

        for ex in (0..n_experts).step_by(step) {
            let gu_name = format!("blk.{l}.ffn_gate_up_exps.{ex}.weight");
            let dn_name = format!("blk.{l}.ffn_down_exps.{ex}.weight");
            let gu_idx = *name_to_idx
                .get(&gu_name)
                .ok_or_else(|| PromoteError::Invariant(format!("missing entry {gu_name}")))?;
            let dn_idx = *name_to_idx
                .get(&dn_name)
                .ok_or_else(|| PromoteError::Invariant(format!("missing entry {dn_name}")))?;

            let gu_dec = decode_expert_entry_logical(rad, gu_idx)?;
            let gu_e = rad.entry_raw(gu_idx);
            let gu_ref = store.read_expert_bf16(
                &gu_hf,
                ex,
                gu_e.shape[0] as usize,
                gu_e.shape[1] as usize,
            )?;
            let eg = relative_l2(&gu_dec, &gu_ref);
            gu_sum += eg;
            gu_max = gu_max.max(eg);

            let dn_dec = decode_expert_entry_logical(rad, dn_idx)?;
            let dn_e = rad.entry_raw(dn_idx);
            let dn_ref = store.read_expert_bf16(
                &dn_hf,
                ex,
                dn_e.shape[0] as usize,
                dn_e.shape[1] as usize,
            )?;
            let ed = relative_l2(&dn_dec, &dn_ref);
            dn_sum += ed;
            dn_max = dn_max.max(ed);
            cnt += 1;
        }
        let denom = cnt.max(1) as f64;
        out.push(LayerCensusRow {
            layer: l,
            is_qsa: l % 4 == 3,
            gu_mean_rel_l2: gu_sum / denom,
            gu_max_rel_l2: gu_max,
            dn_mean_rel_l2: dn_sum / denom,
            dn_max_rel_l2: dn_max,
        });
    }
    Ok(out)
}

fn decode_expert_entry_logical(
    rad: &RadContainer,
    entry_idx: usize,
) -> Result<Vec<f32>, PromoteError> {
    let e = rad.entry_raw(entry_idx);
    let enc = rad.encoding_raw(e.enc);
    match encoding_scheme(&enc) {
        "trellis" | "trellis.mad" => decode_trellis_u4_expert_logical(rad, entry_idx),
        "affine" => {
            let rows = e.shape[0] as usize;
            let cols = e.shape[1] as usize;
            let codes_bytes = rad.plane_bytes(rad.plane_raw(e.plane_first))?;
            let scales_bytes = rad.plane_bytes(rad.plane_raw(e.plane_first + 1))?;
            let codes: Vec<i8> = codes_bytes.iter().map(|&b| b as i8).collect();
            let scales: Vec<u16> = scales_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(decode_fwht128_i8_bf16_matrix(&codes, &scales, rows, cols))
        }
        other => Err(PromoteError::Invariant(format!(
            "unsupported expert scheme {other} at entry {entry_idx}"
        ))),
    }
}

/// Summary returned by [`promote_rad_moe_layers`].
#[derive(Clone, Debug, Serialize)]
pub struct PromoteSummary {
    pub out_path: PathBuf,
    pub total_entries: usize,
    pub promoted_gate_up_entries: usize,
    pub promoted_down_entries: usize,
    pub copied_entries: usize,
    pub mean_promoted_rel_l2: f64,
    pub max_promoted_rel_l2: f64,
    pub base_file_bytes: u64,
    pub out_file_bytes: u64,
}

fn align_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

/// Surgically promote selected layers' routed MoE `ffn_gate_up_exps` and/or
/// `ffn_down_exps` from `TrellisU4` to `AffineI8Bf16` (`fwht128`) directly
/// inside a valid `.rad` v2 container, preserving every untouched tensor,
/// vocab, metadata, and header offset byte-for-byte.
pub fn promote_rad_moe_layers(
    base_rad_path: impl AsRef<Path>,
    bf16_dir: impl AsRef<Path>,
    gate_up_layers: &[usize],
    down_layers: &[usize],
    out_rad_path: impl AsRef<Path>,
) -> Result<PromoteSummary, PromoteError> {
    let base_rad_path = base_rad_path.as_ref();
    let out_rad_path = out_rad_path.as_ref();
    let rad = RadContainer::open(base_rad_path)?;
    let mut store = Bf16SafetensorsStore::open(bf16_dir)?;

    let affine_enc_idx = find_affine_i8_fwht128_encoding(&rad).ok_or_else(|| {
        PromoteError::Invariant(
            "base .rad has no affine/fwht128 (i8 + bf16 group=128) encoding record".to_owned(),
        )
    })?;

    let gu_set: BTreeSet<usize> = gate_up_layers.iter().copied().collect();
    let dn_set: BTreeSet<usize> = down_layers.iter().copied().collect();

    let hdr = *rad.header();
    let dir_count = hdr.dir_count as usize;
    let plane_count = hdr.plane_count as usize;
    let data_off = hdr.data_off;
    let src_bytes = rad.mmap_slice();
    if (data_off as usize) > src_bytes.len() {
        return Err(PromoteError::Invariant(
            "data_off exceeds base file".to_owned(),
        ));
    }

    let mut entries: Vec<RadFileEntry> = (0..dir_count).map(|i| rad.entry_raw(i)).collect();
    let mut planes: Vec<RadFilePlane> = (0..plane_count).map(|i| rad.plane_raw(i as u64)).collect();

    if let Some(parent) = out_rad_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| PromoteError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let out_file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(out_rad_path)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    // Write the entire header..data_off prefix unchanged so vocab/metadata/string
    // absolute offsets stay 100% invariant. Header, directory, and plane tables
    // are patched in place at the end.
    writer
        .write_all(&src_bytes[..data_off as usize])
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;

    let mut cursor = data_off;
    let zero_pad = [0u8; DATA_ALIGN as usize];
    let mut promoted_gu = 0usize;
    let mut promoted_dn = 0usize;
    let mut copied = 0usize;
    let mut err_sum = 0.0f64;
    let mut err_max = 0.0f64;

    for e in &mut entries {
        // Align each entry start to 4096 bytes (RAD2 RAD_ALIGN_UNIT).
        let aligned = align_up(cursor, DATA_ALIGN);
        if aligned > cursor {
            writer
                .write_all(&zero_pad[..(aligned - cursor) as usize])
                .map_err(|source| PromoteError::Io {
                    path: out_rad_path.to_path_buf(),
                    source,
                })?;
            cursor = aligned;
        }

        let name = rad.get_str(e.name).to_owned();
        let promote_kind = if e.expert >= 0 && e.layer >= 0 {
            let l = e.layer as usize;
            if name.contains(".ffn_gate_up_exps.") && gu_set.contains(&l) {
                Some(("gate_up_proj", true))
            } else if name.contains(".ffn_down_exps.") && dn_set.contains(&l) {
                Some(("down_proj", false))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((hf_suffix, is_gu)) = promote_kind {
            if e.n_planes < 2 {
                return Err(PromoteError::Invariant(format!(
                    "{name}: expected >= 2 plane slots for promotion, found {}",
                    e.n_planes
                )));
            }
            let rows = e.shape[0] as usize;
            let cols = e.shape[1] as usize;
            let hf_name = format!(
                "model.language_model.layers.{}.mlp.experts.{hf_suffix}",
                e.layer
            );
            let w_bf16 = store.read_expert_bf16(&hf_name, e.expert as usize, rows, cols)?;
            let mut codes = vec![0i8; rows * cols];
            let mut scales = vec![0u16; rows * (cols / 128)];
            let n_groups = cols / 128;
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(rows.div_ceil(64).max(1));
            if n_threads <= 1 {
                for r in 0..rows {
                    quantize_fwht128_i8_bf16_row(
                        &w_bf16[r * cols..(r + 1) * cols],
                        &mut codes[r * cols..(r + 1) * cols],
                        &mut scales[r * n_groups..(r + 1) * n_groups],
                    );
                }
            } else {
                let chunk_rows = rows.div_ceil(n_threads);
                std::thread::scope(|s| {
                    let mut w_rest = w_bf16.as_slice();
                    let mut c_rest = codes.as_mut_slice();
                    let mut sc_rest = scales.as_mut_slice();
                    while !w_rest.is_empty() {
                        let take_rows = chunk_rows.min(w_rest.len() / cols);
                        let (w_chunk, w_next) = w_rest.split_at(take_rows * cols);
                        let (c_chunk, c_next) = c_rest.split_at_mut(take_rows * cols);
                        let (sc_chunk, sc_next) = sc_rest.split_at_mut(take_rows * n_groups);
                        w_rest = w_next;
                        c_rest = c_next;
                        sc_rest = sc_next;
                        s.spawn(move || {
                            for r in 0..take_rows {
                                quantize_fwht128_i8_bf16_row(
                                    &w_chunk[r * cols..(r + 1) * cols],
                                    &mut c_chunk[r * cols..(r + 1) * cols],
                                    &mut sc_chunk[r * n_groups..(r + 1) * n_groups],
                                );
                            }
                        });
                    }
                });
            }
            // Measure exact round-trip quantization error on row sample for audit telemetry.
            let sample_rows = rows.min(32);
            let decoded = decode_fwht128_i8_bf16_matrix(
                &codes[..sample_rows * cols],
                &scales[..sample_rows * (cols / 128)],
                sample_rows,
                cols,
            );
            let rel = relative_l2(&decoded, &w_bf16[..sample_rows * cols]);
            err_sum += rel;
            err_max = err_max.max(rel);

            let entry_start = cursor;
            let codes_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(codes.as_ptr().cast::<u8>(), codes.len()) };
            writer
                .write_all(codes_bytes)
                .map_err(|source| PromoteError::Io {
                    path: out_rad_path.to_path_buf(),
                    source,
                })?;
            let codes_len = codes_bytes.len() as u64;
            let scales_off = entry_start + codes_len;
            let scales_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(scales.as_ptr().cast::<u8>(), scales.len() * 2)
            };
            writer
                .write_all(scales_bytes)
                .map_err(|source| PromoteError::Io {
                    path: out_rad_path.to_path_buf(),
                    source,
                })?;
            let scales_len = scales_bytes.len() as u64;
            let total_len = codes_len + scales_len;
            cursor = entry_start + total_len;

            let pf = e.plane_first as usize;
            planes[pf] = RadFilePlane {
                offset: entry_start,
                bytes: codes_len,
            };
            planes[pf + 1] = RadFilePlane {
                offset: scales_off,
                bytes: scales_len,
            };
            for extra in 2..e.n_planes as usize {
                planes[pf + extra] = RadFilePlane {
                    offset: 0,
                    bytes: 0,
                };
            }
            e.enc = affine_enc_idx;
            e.n_planes = 2;
            e.offset = entry_start;
            e.bytes = total_len;

            if is_gu {
                promoted_gu += 1;
            } else {
                promoted_dn += 1;
            }
        } else {
            // Byte-for-byte copy of every untouched tensor's exact plane spans.
            let entry_start = cursor;
            let pf = e.plane_first as usize;
            let old_base = e.offset;
            let old_end = old_base
                .checked_add(e.bytes)
                .ok_or_else(|| PromoteError::Invariant(format!("{name}: offset overflow")))?;
            if (old_end as usize) > src_bytes.len() {
                return Err(PromoteError::Invariant(format!(
                    "{name}: source span [{old_base}, {old_end}) out of bounds"
                )));
            }
            writer
                .write_all(&src_bytes[old_base as usize..old_end as usize])
                .map_err(|source| PromoteError::Io {
                    path: out_rad_path.to_path_buf(),
                    source,
                })?;
            let delta = entry_start as i128 - old_base as i128;
            for p in 0..e.n_planes as usize {
                let old_off = planes[pf + p].offset as i128;
                let new_off = old_off + delta;
                if new_off < 0 {
                    return Err(PromoteError::Invariant(format!(
                        "{name}: plane {p} shifted negative ({new_off})"
                    )));
                }
                planes[pf + p].offset = new_off as u64;
            }
            e.offset = entry_start;
            cursor = entry_start + e.bytes;
            copied += 1;
        }
    }

    // Pad final file size to 4096-byte boundary.
    let final_bytes = align_up(cursor, DATA_ALIGN);
    if final_bytes > cursor {
        writer
            .write_all(&zero_pad[..(final_bytes - cursor) as usize])
            .map_err(|source| PromoteError::Io {
                path: out_rad_path.to_path_buf(),
                source,
            })?;
    }
    writer.flush().map_err(|source| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source,
    })?;

    let mut file = writer.into_inner().map_err(|e| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source: e.into_error(),
    })?;

    // Patch updated header, directory table, and plane table in place.
    let mut new_hdr = hdr;
    new_hdr.file_bytes = final_bytes;
    new_hdr.data_bytes = final_bytes - data_off;

    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(as_bytes(&new_hdr)))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;

    file.seek(SeekFrom::Start(hdr.dir_off))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let dir_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            entries.as_ptr().cast::<u8>(),
            entries.len() * std::mem::size_of::<RadFileEntry>(),
        )
    };
    file.write_all(dir_bytes)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;

    file.seek(SeekFrom::Start(hdr.plane_off))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let plane_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            planes.as_ptr().cast::<u8>(),
            planes.len() * std::mem::size_of::<RadFilePlane>(),
        )
    };
    file.write_all(plane_bytes)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    file.flush().map_err(|source| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source,
    })?;

    let promoted_total = promoted_gu + promoted_dn;
    Ok(PromoteSummary {
        out_path: out_rad_path.to_path_buf(),
        total_entries: dir_count,
        promoted_gate_up_entries: promoted_gu,
        promoted_down_entries: promoted_dn,
        copied_entries: copied,
        mean_promoted_rel_l2: if promoted_total > 0 {
            err_sum / promoted_total as f64
        } else {
            0.0
        },
        max_promoted_rel_l2: err_max,
        base_file_bytes: hdr.file_bytes,
        out_file_bytes: final_bytes,
    })
}

/// Rewrite a `.rad` v2 container byte-for-byte so every non-empty tensor entry
/// starts on a 4096-byte page boundary (`RAD_ALIGN_UNIT`), preventing page
/// boundary straddling on mmap reads (`ple_ngram`, `token_embd`) and ensuring
/// strict RAD2 validator compatibility (`rad-info`).
pub fn realign_rad_4k(src_rad_path: &Path, out_rad_path: &Path) -> Result<(u64, usize), PromoteError> {
    let rad = RadContainer::open(src_rad_path)?;
    let hdr = *rad.header();
    let src_bytes = rad.mmap_slice();
    let data_off = hdr.data_off;
    if (data_off as usize) > src_bytes.len() || (data_off % DATA_ALIGN) != 0 {
        return Err(PromoteError::Invariant(format!(
            "source data_off {} invalid or unaligned (file len {})",
            data_off,
            src_bytes.len()
        )));
    }

    let mut entries: Vec<RadFileEntry> = (0..hdr.dir_count as usize)
        .map(|i| rad.entry_raw(i))
        .collect();
    let mut planes: Vec<RadFilePlane> = (0..hdr.plane_count)
        .map(|i| rad.plane_raw(i))
        .collect();

    let out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_rad_path)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let mut writer = BufWriter::with_capacity(16 * 1024 * 1024, out_file);
    writer
        .write_all(&src_bytes[..data_off as usize])
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;

    let mut cursor = data_off;
    let zero_pad = [0u8; DATA_ALIGN as usize];
    let mut realigned = 0usize;

    for e in &mut entries {
        if e.bytes == 0 {
            continue;
        }
        let aligned = align_up(cursor, DATA_ALIGN);
        if aligned > cursor {
            writer
                .write_all(&zero_pad[..(aligned - cursor) as usize])
                .map_err(|source| PromoteError::Io {
                    path: out_rad_path.to_path_buf(),
                    source,
                })?;
            cursor = aligned;
        }
        let entry_start = cursor;
        let old_base = e.offset;
        if old_base % DATA_ALIGN != 0 {
            realigned += 1;
        }
        let old_end = old_base
            .checked_add(e.bytes)
            .ok_or_else(|| PromoteError::Invariant("entry offset overflow".to_owned()))?;
        if (old_end as usize) > src_bytes.len() {
            return Err(PromoteError::Invariant(format!(
                "source span [{old_base}, {old_end}) out of bounds"
            )));
        }
        writer
            .write_all(&src_bytes[old_base as usize..old_end as usize])
            .map_err(|source| PromoteError::Io {
                path: out_rad_path.to_path_buf(),
                source,
            })?;
        let pf = e.plane_first as usize;
        let delta = entry_start as i128 - old_base as i128;
        for p in 0..e.n_planes as usize {
            let new_off = planes[pf + p].offset as i128 + delta;
            if new_off < 0 {
                return Err(PromoteError::Invariant(format!(
                    "plane {p} shifted negative ({new_off})"
                )));
            }
            planes[pf + p].offset = new_off as u64;
        }
        e.offset = entry_start;
        cursor = entry_start + e.bytes;
    }

    let final_bytes = align_up(cursor, DATA_ALIGN);
    if final_bytes > cursor {
        writer
            .write_all(&zero_pad[..(final_bytes - cursor) as usize])
            .map_err(|source| PromoteError::Io {
                path: out_rad_path.to_path_buf(),
                source,
            })?;
    }
    writer.flush().map_err(|source| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source,
    })?;

    let mut file = writer.into_inner().map_err(|e| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source: e.into_error(),
    })?;

    let mut new_hdr = hdr;
    new_hdr.file_bytes = final_bytes;
    new_hdr.data_bytes = final_bytes - data_off;
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.write_all(as_bytes(&new_hdr)))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    file.seek(SeekFrom::Start(hdr.dir_off))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let dir_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            entries.as_ptr().cast::<u8>(),
            entries.len() * std::mem::size_of::<RadFileEntry>(),
        )
    };
    file.write_all(dir_bytes)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    file.seek(SeekFrom::Start(hdr.plane_off))
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    let plane_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            planes.as_ptr().cast::<u8>(),
            planes.len() * std::mem::size_of::<RadFilePlane>(),
        )
    };
    file.write_all(plane_bytes)
        .map_err(|source| PromoteError::Io {
            path: out_rad_path.to_path_buf(),
            source,
        })?;
    file.flush().map_err(|source| PromoteError::Io {
        path: out_rad_path.to_path_buf(),
        source,
    })?;

    Ok((final_bytes, realigned))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht128_i8_bf16_roundtrip_and_dot_parity() {
        let rows = 16usize;
        let cols = 512usize;
        let mut seed = 0x5EED_C0DEu32;
        let mut next_f32 = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.08
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| next_f32()).collect();
        let x: Vec<f32> = (0..cols).map(|_| next_f32() * 10.0).collect();

        let mut codes = vec![0i8; rows * cols];
        let mut scales = vec![0u16; rows * (cols / 128)];
        for r in 0..rows {
            quantize_fwht128_i8_bf16_row(
                &w[r * cols..(r + 1) * cols],
                &mut codes[r * cols..(r + 1) * cols],
                &mut scales[r * (cols / 128)..(r + 1) * (cols / 128)],
            );
        }

        // 1. Logical weight round-trip matches to < 0.8% relative L2 error.
        let dec = decode_fwht128_i8_bf16_matrix(&codes, &scales, rows, cols);
        let rel = relative_l2(&dec, &w);
        assert!(rel < 0.008, "expected rel_l2 < 0.008, got {rel}");

        // 2. Rotated activation dot matches logical dot without extra /128.
        let mut x_rot = vec![0.0f32; cols];
        for g in 0..cols / 128 {
            let mut buf = [0.0f32; 128];
            buf.copy_from_slice(&x[g * 128..(g + 1) * 128]);
            fwht_128_inplace(&mut buf);
            x_rot[g * 128..(g + 1) * 128].copy_from_slice(&buf);
        }
        let mut y_ref = vec![0.0f32; rows];
        let mut y_gpu = vec![0.0f32; rows];
        for r in 0..rows {
            let mut s_ref = 0.0f32;
            for k in 0..cols {
                s_ref += w[r * cols + k] * x[k];
            }
            y_ref[r] = s_ref;

            let mut s_gpu = 0.0f32;
            for g in 0..cols / 128 {
                let ws = decode_bf16_to_f32(scales[r * (cols / 128) + g]);
                let mut acc = 0.0f32;
                for j in 0..128 {
                    let k = g * 128 + j;
                    acc += (codes[r * cols + k] as f32) * x_rot[k];
                }
                s_gpu += acc * ws;
            }
            y_gpu[r] = s_gpu;
        }
        let dot_rel = relative_l2(&y_gpu, &y_ref);
        assert!(dot_rel < 0.01, "expected dot rel_l2 < 0.01, got {dot_rel}");
    }

    #[test]
    fn promote_rad_moe_layers_end_to_end_preserves_untouched_and_promotes_selected() {
        use crate::rad::{
            RAD_ENC_MAX_PLANES, RAD_ENC_STR, RAD_FORMAT_VER, RAD_MAGIC, RAD_P_INT, RadEncPlane,
            RadFileHeader, RadFileKv,
        };

        let tmp = std::env::temp_dir().join(format!("ferrite_promote_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Build a synthetic BF16 single-file safetensors with L0/L1 down_proj [2, 16, 256].
        let n_exp = 2usize;
        let rows = 16usize;
        let cols = 256usize;
        let elems_per_tensor = n_exp * rows * cols;
        let bytes_per_tensor = elems_per_tensor * 2;
        let mut seed = 0x1234_5678u32;
        let mut next_bf16 = || -> u16 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32);
            f32_to_bf16_rne((u - 0.5) * 0.12)
        };
        let mut tensor_bytes = Vec::with_capacity(bytes_per_tensor * 2);
        let mut l0_e1_ref = Vec::with_capacity(rows * cols);
        for t_idx in 0..2usize {
            for ex in 0..n_exp {
                for _ in 0..(rows * cols) {
                    let b = next_bf16();
                    if t_idx == 0 && ex == 1 {
                        l0_e1_ref.push(decode_bf16_to_f32(b));
                    }
                    tensor_bytes.extend_from_slice(&b.to_le_bytes());
                }
            }
        }
        let header_json = serde_json::json!({
            "model.language_model.layers.0.mlp.experts.down_proj": {
                "dtype": "BF16",
                "shape": [n_exp, rows, cols],
                "data_offsets": [0, bytes_per_tensor]
            },
            "model.language_model.layers.1.mlp.experts.down_proj": {
                "dtype": "BF16",
                "shape": [n_exp, rows, cols],
                "data_offsets": [bytes_per_tensor, bytes_per_tensor * 2]
            }
        })
        .to_string();
        let mut st_file = Vec::new();
        st_file.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        st_file.extend_from_slice(header_json.as_bytes());
        st_file.extend_from_slice(&tensor_bytes);
        std::fs::write(tmp.join("model.safetensors"), &st_file).unwrap();

        // 2. Build a synthetic base .rad with 2 encodings (0=trellis u4, 1=affine i8/bf16 fwht128),
        //    5 entries: L0 down ex0/ex1 (trellis), L1 down ex0/ex1 (trellis), and an untouched sentinel.
        let names = [
            "blk.0.ffn_down_exps.0.weight",
            "blk.0.ffn_down_exps.1.weight",
            "blk.1.ffn_down_exps.0.weight",
            "blk.1.ffn_down_exps.1.weight",
            "blk.0.attn_hc_norm.weight",
        ];
        let mut blob = vec![0u8];
        let mut name_offs = Vec::new();
        for n in &names {
            name_offs.push(blob.len() as u64);
            blob.extend_from_slice(n.as_bytes());
            blob.push(0);
        }
        let key_nl = blob.len() as u64;
        blob.extend_from_slice(b"n_layers\0");

        let header_size = std::mem::size_of::<RadFileHeader>() as u64;
        let str_off = header_size;
        let meta_off = str_off + blob.len() as u64;
        let dir_off = meta_off + std::mem::size_of::<RadFileKv>() as u64;
        let n_entries = names.len() as u64;
        let plane_off = dir_off + n_entries * std::mem::size_of::<RadFileEntry>() as u64;
        let n_planes = 9u64; // 4 experts * 2 planes + 1 sentinel * 1 plane
        let enc_off = plane_off + n_planes * std::mem::size_of::<RadFilePlane>() as u64;
        let data_off = align_up(
            enc_off + 2 * std::mem::size_of::<RadEncoding>() as u64,
            DATA_ALIGN,
        );
        const BASE_ENTRY_BYTES: u64 = 2560;
        let file_bytes = align_up(data_off + n_entries * BASE_ENTRY_BYTES, DATA_ALIGN);

        let hdr = RadFileHeader {
            magic: RAD_MAGIC,
            version: RAD_FORMAT_VER,
            file_bytes,
            arch_id: 0,
            model_name: 0,
            quant: 0,
            recipe: 0,
            created_by: 0,
            str_off,
            str_bytes: blob.len() as u64,
            meta_off,
            meta_count: 1,
            dir_off,
            dir_count: n_entries,
            plane_off,
            plane_count: n_planes,
            enc_off,
            enc_count: 2,
            vocab_off: 0,
            vocab_bytes: 0,
            prof_off: 0,
            prof_count: 0,
            data_off,
            data_bytes: file_bytes - data_off,
            aux_vocab_off: 0,
            aux_vocab_bytes: 0,
            reserved: [0; 6],
        };
        let mut rad_buf = Vec::new();
        rad_buf.extend_from_slice(as_bytes(&hdr));
        rad_buf.extend_from_slice(&blob);
        rad_buf.extend_from_slice(as_bytes(&RadFileKv {
            key: key_nl,
            kv_type: RAD_P_INT,
            pad: 0,
            raw_val: 2,
        }));

        let mut pcur = 0u64;
        for i in 0..names.len() {
            let is_exp = i < 4;
            let e = RadFileEntry {
                name: name_offs[i],
                quantizer: 0,
                options: 0,
                enc: 0,
                rank: 2,
                shape: [rows as i64, cols as i64, 0, 0, 0, 0],
                layer: if i < 2 || i == 4 { 0 } else { 1 },
                expert: if is_exp { (i % 2) as i32 } else { -1 },
                slot: 0,
                n_planes: if is_exp { 2 } else { 1 },
                plane_first: pcur,
                offset: data_off + i as u64 * BASE_ENTRY_BYTES,
                bytes: BASE_ENTRY_BYTES,
                reserved: [0; 2],
            };
            pcur += e.n_planes as u64;
            rad_buf.extend_from_slice(as_bytes(&e));
        }
        for i in 0..names.len() {
            let base = data_off + i as u64 * BASE_ENTRY_BYTES;
            if i < 4 {
                rad_buf.extend_from_slice(as_bytes(&RadFilePlane {
                    offset: base,
                    bytes: 2048,
                }));
                rad_buf.extend_from_slice(as_bytes(&RadFilePlane {
                    offset: base + 2048,
                    bytes: 512,
                }));
            } else {
                rad_buf.extend_from_slice(as_bytes(&RadFilePlane {
                    offset: base,
                    bytes: BASE_ENTRY_BYTES,
                }));
            }
        }
        let mk_enc = |scheme: &str, tf: &str, c_dt: u32, s_dt: u32| -> RadEncoding {
            let mut enc = RadEncoding {
                scheme: [0; RAD_ENC_STR],
                transform: [0; RAD_ENC_STR],
                n_planes: 2,
                reserved: 0,
                plane: [RadEncPlane {
                    role: [0; RAD_ENC_STR],
                    dtype: 0,
                    kind: 0,
                    block: [0, 0],
                    extent: [0, 0],
                }; RAD_ENC_MAX_PLANES],
            };
            enc.scheme[..scheme.len()].copy_from_slice(scheme.as_bytes());
            enc.transform[..tf.len()].copy_from_slice(tf.as_bytes());
            enc.plane[0].role[..5].copy_from_slice(b"codes");
            enc.plane[0].dtype = c_dt;
            enc.plane[1].role[..5].copy_from_slice(b"scale");
            enc.plane[1].dtype = s_dt;
            enc.plane[1].block = [1, 128];
            enc
        };
        rad_buf.extend_from_slice(as_bytes(&mk_enc(
            "trellis",
            "fwht128",
            RadDtype::U4 as u32,
            RadDtype::F32 as u32,
        )));
        rad_buf.extend_from_slice(as_bytes(&mk_enc(
            "affine",
            "fwht128",
            RadDtype::I8 as u32,
            RadDtype::Bf16 as u32,
        )));
        rad_buf.resize(file_bytes as usize, 0);
        // Write unique sentinel pattern into untouched L1 expert and norm tensor.
        let l1_off = (data_off + 2 * BASE_ENTRY_BYTES) as usize;
        let sentinel_off = (data_off + 4 * BASE_ENTRY_BYTES) as usize;
        for (k, b) in rad_buf[l1_off..l1_off + BASE_ENTRY_BYTES as usize]
            .iter_mut()
            .enumerate()
        {
            *b = ((k * 7 + 3) & 0xFF) as u8;
        }
        for (k, b) in rad_buf[sentinel_off..sentinel_off + BASE_ENTRY_BYTES as usize]
            .iter_mut()
            .enumerate()
        {
            *b = ((k * 13 + 5) & 0xFF) as u8;
        }
        let base_path = tmp.join("base.rad");
        let out_path = tmp.join("promoted.rad");
        std::fs::write(&base_path, &rad_buf).unwrap();

        // 3. Promote ONLY layer 0 down_proj; verify L0 promoted to AffineI8Bf16,
        //    L1 + sentinel preserved byte-for-byte, and L0 decodes to <0.8% rel_l2 vs BF16!
        let summary = promote_rad_moe_layers(&base_path, &tmp, &[], &[0], &out_path).unwrap();
        assert_eq!(summary.promoted_gate_up_entries, 0);
        assert_eq!(summary.promoted_down_entries, 2);
        assert_eq!(summary.copied_entries, 3);
        assert!(summary.mean_promoted_rel_l2 < 0.008);

        let out_rad = RadContainer::open(&out_path).unwrap();
        assert_eq!(out_rad.entry_raw(0).enc, 1);
        assert_eq!(out_rad.entry_raw(1).enc, 1);
        assert_eq!(out_rad.entry_raw(2).enc, 0);
        assert_eq!(out_rad.entry_raw(3).enc, 0);
        for idx in 0..out_rad.header().dir_count as usize {
            let er = out_rad.entry_raw(idx);
            if er.bytes > 0 {
                assert_eq!(er.offset % 4096, 0, "entry {idx} offset not 4096-aligned");
            }
        }
        let decoded_l0_e1 = decode_expert_entry_logical(&out_rad, 1).unwrap();
        let rel = relative_l2(&decoded_l0_e1, &l0_e1_ref);
        assert!(rel < 0.008, "promoted L0 ex1 rel_l2 too high: {rel}");

        let base_rad = RadContainer::open(&base_path).unwrap();
        assert_eq!(
            out_rad
                .plane_bytes(out_rad.plane_raw(out_rad.entry_raw(2).plane_first))
                .unwrap(),
            base_rad
                .plane_bytes(base_rad.plane_raw(base_rad.entry_raw(2).plane_first))
                .unwrap()
        );
        assert_eq!(
            out_rad
                .plane_bytes(out_rad.plane_raw(out_rad.entry_raw(4).plane_first))
                .unwrap(),
            base_rad
                .plane_bytes(base_rad.plane_raw(base_rad.entry_raw(4).plane_first))
                .unwrap()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
