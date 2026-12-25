//! Minimal safetensors container reader for the Tier 2 LoRA adapter path.
//!
//! Layout: u64-LE header length + JSON header object + packed tensor data.
//! F32 / F64 / F16 / BF16 tensors widen to f32 on read; every other dtype
//! fails closed. The optional `metadata` object maps to
//! [`SafetensorsFile::metadata`].

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use serde::Serialize;
use thiserror::Error;

/// Safetensors reader errors (fail-closed).
#[derive(Debug, Error)]
pub enum StError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("safetensors header: {0}")]
    Header(String),
}

/// Safetensors tensor dtype (the float family the adapter format uses).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum StDtype {
    F32,
    F64,
    F16,
    Bf16,
}

impl StDtype {
    /// Canonical safetensors dtype spellings (plus the common aliases).
    fn parse(s: &str) -> Option<StDtype> {
        match s {
            "F32" | "FLOAT" => Some(StDtype::F32),
            "F64" | "DOUBLE" => Some(StDtype::F64),
            "F16" | "HALF" => Some(StDtype::F16),
            "BF16" | "BFLOAT16" => Some(StDtype::Bf16),
            _ => None,
        }
    }

    fn item_bytes(self) -> usize {
        match self {
            StDtype::F32 => 4,
            StDtype::F64 => 8,
            StDtype::F16 | StDtype::Bf16 => 2,
        }
    }
}

/// One parsed safetensors tensor, widened to f32.
#[derive(Clone, Debug, Serialize)]
pub struct SafetensorsTensor {
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    /// Row-major f32 data (prod(shape) elements).
    pub data: Vec<f32>,
}

impl SafetensorsTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A parsed .safetensors container: tensor table + metadata.
#[derive(Clone, Debug, Default)]
pub struct SafetensorsFile {
    pub tensors: BTreeMap<String, SafetensorsTensor>,
    pub metadata: BTreeMap<String, String>,
}

/// Exact IEEE/OCP FP16 -> f32 conversion (subnormals + inf/nan included).
fn decode_f16_to_f32(raw: u16) -> f32 {
    let sign = if raw & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = (raw >> 10) & 0x1F;
    let mant = raw & 0x3FF;
    if exp == 0 {
        // Subnormal: mant / 1024 * 2^-14 == mant * 2^-24.
        sign * (mant as f32) * 2f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + (mant as f32) / 1024.0) * 2f32.powi(exp as i32 - 15)
    }
}

/// Exact BF16 -> f32 conversion (extend the low 16 mantissa bits).
fn decode_bf16_to_f32(raw: u16) -> f32 {
    f32::from_bits(u32::from(raw) << 16)
}

impl SafetensorsFile {
    /// Open + parse a .safetensors file from disk.
    pub fn open(path: &Path) -> Result<SafetensorsFile, StError> {
        let bytes = fs::read(path).map_err(|e| StError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        SafetensorsFile::from_bytes(&bytes)
    }

    /// Parse a .safetensors container from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<SafetensorsFile, StError> {
        let bad = |m: String| StError::Header(m);
        if bytes.len() < 8 {
            return Err(bad("file shorter than the 8-byte header length".into()));
        }
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        let header_end = match header_len.checked_add(8) {
            Some(end) if header_len > 0 && end <= bytes.len() => end,
            _ => {
                return Err(bad(format!(
                    "header length {header_len} out of bounds (file {} B)",
                    bytes.len()
                )));
            }
        };
        let header_json = std::str::from_utf8(&bytes[8..header_end])
            .map_err(|e| bad(format!("header is not UTF-8: {e}")))?;
        let header: serde_json::Value = serde_json::from_str(header_json)
            .map_err(|e| bad(format!("header JSON parse failed: {e}")))?;
        let obj = header
            .as_object()
            .ok_or_else(|| bad("header JSON is not an object".into()))?;

        let data = &bytes[header_end..];
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();

        for (key, val) in obj {
            // The canonical safetensors metadata key is `__metadata__`
            // (the HF/PEFT convention the real dpo-v3-med adapter uses);
            // the bare `metadata` key stays accepted for the fixtures.
            if key == "metadata" || key == "__metadata__" {
                let mobj = val
                    .as_object()
                    .ok_or_else(|| bad("metadata is not an object".into()))?;
                for (mk, mv) in mobj {
                    let s = match mv {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    metadata.insert(mk.clone(), s);
                }
                continue;
            }
            let tobj = val
                .as_object()
                .ok_or_else(|| bad(format!("tensor {key} entry is not an object")))?;
            let dtype_s = tobj
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| bad(format!("tensor {key} has no dtype")))?;
            let dtype = StDtype::parse(dtype_s)
                .ok_or_else(|| bad(format!("tensor {key}: unsupported dtype {dtype_s}")))?;
            let shape_v = tobj
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| bad(format!("tensor {key} has no shape array")))?;
            let mut shape = Vec::with_capacity(shape_v.len());
            for d in shape_v {
                let n = d
                    .as_u64()
                    .ok_or_else(|| bad(format!("tensor {key}: non-integer shape dim")))?
                    as usize;
                shape.push(n);
            }
            let offs_v = tobj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| bad(format!("tensor {key} has no data_offsets pair")))?;
            let start = offs_v[0].as_u64().unwrap_or(u64::MAX) as usize;
            let end = offs_v[1].as_u64().unwrap_or(u64::MAX) as usize;
            if end < start
                || header_end
                    .checked_add(end)
                    .map_or(true, |total| total > bytes.len())
            {
                return Err(bad(format!(
                    "tensor {key}: data_offsets [{start}, {end}) out of bounds"
                )));
            }
            let raw = &data[start..end];
            let ib = dtype.item_bytes();
            if raw.len() != ib * shape.iter().product::<usize>() {
                return Err(bad(format!(
                    "tensor {key}: data slice {} B != {ib} B x shape {shape:?}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / ib);
            match dtype {
                StDtype::F32 => {
                    for chunk in raw.chunks_exact(4) {
                        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                }
                StDtype::F64 => {
                    for chunk in raw.chunks_exact(8) {
                        out.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
                    }
                }
                StDtype::F16 => {
                    for chunk in raw.chunks_exact(2) {
                        out.push(decode_f16_to_f32(u16::from_le_bytes(
                            chunk.try_into().unwrap(),
                        )));
                    }
                }
                StDtype::Bf16 => {
                    for chunk in raw.chunks_exact(2) {
                        out.push(decode_bf16_to_f32(u16::from_le_bytes(
                            chunk.try_into().unwrap(),
                        )));
                    }
                }
            }
            tensors.insert(
                key.clone(),
                SafetensorsTensor {
                    dtype,
                    shape,
                    data: out,
                },
            );
        }

        Ok(SafetensorsFile { tensors, metadata })
    }
}
