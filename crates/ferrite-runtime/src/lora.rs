//! Ferrite v0.3 Tier 2 — LoRA adapter core types: PEFT-style parse +
//! validate over a safetensors container, and the HF target -> ferrite
//! trunk tensor map.
//!
//! Fail-closed rules: orphan lora_A / lora_B tensors, rank mismatch
//! (metadata rank wins when present), rank <= 0, alpha <= 0, and unknown
//! target modules all error. Routed-expert targets (`mlp.experts.*`) are
//! skipped, never an error. Every mapped trunk projection lives in the
//! FWHT-128-rotated plane, so rotated targets require in % 128 == 0 and
//! out % 128 == 0.

use std::path::Path;

use serde::Serialize;
use thiserror::Error;

use crate::lora_safetensors::SafetensorsFile;

#[cfg(test)]
#[path = "lora_tests.rs"]
mod tests;

/// PEFT adapter tensor key suffixes.
pub const LORA_A_SUFFIX: &str = ".lora_A.weight";
pub const LORA_B_SUFFIX: &str = ".lora_B.weight";

/// One LoRA matrix, row-major. A is [rank, in_features], B is
/// [out_features, rank].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LoraMatrix {
    pub rows: usize,
    pub cols: usize,
    /// Row-major data (rows * cols elements).
    pub data: Vec<f32>,
}

impl LoraMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }

    pub fn at(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }
}

/// One validated adapter module: the HF target path, its ferrite trunk
/// tensor, and the logical-basis A / B planes.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LoraModule {
    /// HF target-module path, e.g. model.layers.3.self_attn.q_proj.
    pub target: String,
    /// Ferrite trunk tensor name, e.g. attn_qg (folded under blk.N).
    pub trunk_tensor: String,
    /// Trunk layer index parsed from the target path (None for globals).
    pub layer: Option<usize>,
    /// Down projection [rank, in_features] (logical basis).
    pub a: LoraMatrix,
    /// Up projection [out_features, rank] (logical basis).
    pub b: LoraMatrix,
    /// The trunk tensor lives in the FWHT-128-rotated plane.
    pub rotated: bool,
}

/// A parsed + validated LoRA adapter.
#[derive(Clone, Debug, Serialize)]
pub struct LoraAdapter {
    /// Adapter name (the key it is cached under in `LoraRuntime`).
    pub name: String,
    /// LoRA rank (all A matrices agree).
    pub rank: usize,
    /// LoRA alpha (scaling numerator).
    pub alpha: f32,
    /// alpha / rank — the side-branch gain.
    pub scaling: f32,
    /// Target-module patterns from metadata (or the derived module list
    /// when the metadata key is absent).
    pub target_modules: Vec<String>,
    /// Validated modules, sorted by (layer, target) for determinism.
    pub modules: Vec<LoraModule>,
    /// Routed-expert tensors skipped at parse time.
    pub skipped_experts: usize,
}

/// Tier 2 LoRA errors (fail-closed).
#[derive(Debug, Error)]
pub enum LoraError {
    #[error(transparent)]
    St(#[from] crate::lora_safetensors::StError),
    #[error("adapter {name}: {msg}")]
    Adapter { name: String, msg: String },
}

/// Where one HF target module lands in the ferrite trunk.
enum TargetMap {
    /// Mapped trunk tensor (always FWHT-128-rotated) + layer index.
    Trunk {
        tensor: &'static str,
        layer: Option<usize>,
    },
    /// Routed-expert target — skipped, never an error.
    Expert,
    /// Unknown target — fail closed.
    Unknown,
}

/// Map one HF target-module path onto its ferrite trunk tensor.
///
/// Accepts `model.layers.N.<rest>` and `blk.N.<rest>` prefixes. The DPO
/// target regex covers the language-model attention and MLP projections
/// (q/k/v/o, in_proj_qkv/z, out_proj, gate/up/down — bare and under
/// `mlp.shared_expert.*`) and excludes routed experts.
fn map_target_to_trunk(target: &str) -> TargetMap {
    let (layered, rest) = match target.split_once(".layers.") {
        Some((_, r)) => (true, r),
        None => match target.split_once('.') {
            Some(("blk", r)) => (true, r),
            _ => (false, target),
        },
    };
    let mut parts = rest.splitn(2, '.');
    let head = parts.next().unwrap_or("");
    let tail = parts.next().unwrap_or("");
    let layer: Option<usize> = if layered {
        head.parse::<usize>().ok()
    } else {
        None
    };
    let rest = if layered { tail } else { rest };

    let tensor = match rest {
        // QSA attention projections.
        "self_attn.q_proj" => "attn_qg",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        // GDN input projections: qkv + z share ssm_inz.
        "linear_attn.in_proj_qkv" => "ssm_inz",
        "linear_attn.in_proj_z" => "ssm_inz",
        // GDN output projection: the linear-attention block's out_proj is
        // the trunk's ssm_out plane (the real dpo-v3-med adapter targets
        // it explicitly; same trunk tensor class as self_attn.o_proj).
        "linear_attn.out_proj" => "ssm_out",
        // Shared-expert MLP projections (the real dpo-v3-med adapter
        // targets the shared expert explicitly; the fused gate_up plane
        // takes both gate and up, exactly like the bare mlp.* targets).
        "mlp.shared_expert.gate_proj" => "ffn_gate_up_shexp",
        "mlp.shared_expert.up_proj" => "ffn_gate_up_shexp",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp",
        // Shared-expert MLP projections (routed experts excluded).
        "mlp.gate_proj" => "ffn_gate_up_shexp",
        "mlp.up_proj" => "ffn_gate_up_shexp",
        "mlp.down_proj" => "ffn_down_shexp",
        // Routed experts (per-expert or Unsloth fused): skipped, never an error.
        _ if rest == "mlp.experts" || rest.starts_with("mlp.experts.") => return TargetMap::Expert,
        _ => return TargetMap::Unknown,
    };
    TargetMap::Trunk { tensor, layer }
}

impl LoraAdapter {
    /// Parse + validate a PEFT-style LoRA adapter from a safetensors file on
    /// disk, checking for a sibling `adapter_config.json` in `path.parent()`
    /// for `lora_alpha` (falling back to safetensors `__metadata__`, then
    /// `rank` when absent).
    pub fn from_safetensors_path(name: &str, path: &Path) -> Result<Self, LoraError> {
        let file = SafetensorsFile::open(path)?;
        let mut config_alpha: Option<f32> = None;
        let mut config_rank: Option<usize> = None;
        if let Some(cfg_path) = path.parent().map(|d| d.join("adapter_config.json"))
            && cfg_path.is_file()
        {
            let raw = std::fs::read_to_string(&cfg_path).map_err(|e| LoraError::Adapter {
                name: name.to_string(),
                msg: format!("failed to read {}: {e}", cfg_path.display()),
            })?;
            let cfg: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| LoraError::Adapter {
                    name: name.to_string(),
                    msg: format!("failed to parse {}: {e}", cfg_path.display()),
                })?;
            if let Some(r_val) = cfg.get("r").filter(|v| !v.is_null()) {
                let r = r_val.as_u64().ok_or_else(|| LoraError::Adapter {
                    name: name.to_string(),
                    msg: format!("adapter_config.json r {:?} is not a positive integer", r_val),
                })?;
                config_rank = Some(r as usize);
            }
            if let Some(a_val) = cfg.get("lora_alpha").filter(|v| !v.is_null()) {
                let a = a_val.as_f64().ok_or_else(|| LoraError::Adapter {
                    name: name.to_string(),
                    msg: format!("adapter_config.json lora_alpha {:?} is not a number", a_val),
                })? as f32;
                config_alpha = Some(a);
            }
        }
        Self::from_safetensors_with_overrides(name, &file, config_rank, config_alpha)
    }

    /// Parse + validate a PEFT-style LoRA adapter from an already-loaded
    /// safetensors file.
    pub fn from_safetensors(name: &str, file: &SafetensorsFile) -> Result<Self, LoraError> {
        Self::from_safetensors_with_overrides(name, file, None, None)
    }

    fn from_safetensors_with_overrides(
        name: &str,
        file: &SafetensorsFile,
        config_rank: Option<usize>,
        config_alpha: Option<f32>,
    ) -> Result<Self, LoraError> {
        let err = |msg: String| LoraError::Adapter {
            name: name.to_string(),
            msg,
        };
        // Group <module>.lora_A.weight / <module>.lora_B.weight pairs.
        let mut a_keys: Vec<&str> = Vec::new();
        let mut b_keys: Vec<&str> = Vec::new();
        for key in file.tensors.keys() {
            if key.ends_with(LORA_A_SUFFIX) {
                a_keys.push(key);
            } else if key.ends_with(LORA_B_SUFFIX) {
                b_keys.push(key);
            }
        }
        a_keys.sort();
        b_keys.sort();
        let mut modules: Vec<LoraModule> = Vec::with_capacity(a_keys.len());
        let mut skipped_experts = 0usize;
        let mut rank: Option<usize> = None;
        for ak in &a_keys {
            let target = &ak[..ak.len() - LORA_A_SUFFIX.len()];
            let bk = format!("{target}{LORA_B_SUFFIX}");
            let Some(b_tensor) = file.tensors.get(&bk) else {
                return Err(err(format!("orphan {ak}: no matching {bk}")));
            };
            let a_tensor = file.tensors.get(*ak).unwrap();
            if a_tensor.shape.len() != 2 || b_tensor.shape.len() != 2 {
                return Err(err(format!(
                    "{target}: lora_A/lora_B must be 2-D, got {:?} / {:?}",
                    a_tensor.shape, b_tensor.shape
                )));
            }
            let (ar, ain) = (a_tensor.shape[0], a_tensor.shape[1]);
            let (bout, br) = (b_tensor.shape[0], b_tensor.shape[1]);
            if ar != br {
                return Err(err(format!(
                    "{target}: rank mismatch A [{ar}, {ain}] vs B [{bout}, {br}]"
                )));
            }
            match map_target_to_trunk(target) {
                TargetMap::Expert => {
                    // Routed experts (including Unsloth fused 256-expert LoRA
                    // tensors with rank = 256 * r) are skipped before trunk
                    // rank consistency checks.
                    skipped_experts += 1;
                }
                TargetMap::Unknown => {
                    return Err(err(format!("unknown target module {target}")));
                }
                TargetMap::Trunk { tensor, layer } => {
                    match rank {
                        None => rank = Some(ar),
                        Some(r) if r != ar => {
                            return Err(err(format!(
                                "{target}: rank {ar} disagrees with adapter rank {r}"
                            )));
                        }
                        _ => {}
                    }
                    // Every mapped trunk projection lives in the
                    // FWHT-128-rotated plane: the rotation groups are 128
                    // wide on both the in and out dimensions.
                    if ain % 128 != 0 || bout % 128 != 0 {
                        return Err(err(format!(
                            "{target}: rotated trunk {tensor} needs in % 128 == 0 and out % 128 == 0 (got in={ain}, out={bout})"
                        )));
                    }
                    let a = LoraMatrix::new(ar, ain, a_tensor.data.clone());
                    let b = LoraMatrix::new(bout, br, b_tensor.data.clone());
                    modules.push(LoraModule {
                        target: target.to_string(),
                        trunk_tensor: tensor.to_string(),
                        layer,
                        a,
                        b,
                        rotated: true,
                    });
                }
            }
        }
        for bk in &b_keys {
            let target = &bk[..bk.len() - LORA_B_SUFFIX.len()];
            let ak = format!("{target}{LORA_A_SUFFIX}");
            if !file.tensors.contains_key(&ak) {
                return Err(err(format!("orphan {bk}: no matching {ak}")));
            }
        }
        let rank = rank.ok_or_else(|| err("no lora_A tensors found".into()))?;
        // Metadata rank wins when present and must agree with the tensors.
        let rank = match file.metadata.get("rank") {
            Some(s) => {
                let r: usize = s
                    .trim()
                    .parse()
                    .map_err(|_| err(format!("metadata rank {s:?} is not an integer")))?;
                if r != rank {
                    return Err(err(format!(
                        "metadata rank {r} disagrees with tensor rank {rank}"
                    )));
                }
                r
            }
            None => rank,
        };
        if let Some(r) = config_rank
            && r != rank
        {
            return Err(err(format!(
                "adapter_config.json r {r} disagrees with tensor rank {rank}"
            )));
        }
        if rank == 0 {
            return Err(err("rank must be > 0".into()));
        }
        // Alpha precedence: sibling adapter_config.json `lora_alpha` ->
        // safetensors `__metadata__` (`alpha` / `lora_alpha`) -> `rank` (unit scaling).
        let alpha: f32 = match config_alpha {
            Some(a) => a,
            None => match file.metadata.get("alpha").or_else(|| file.metadata.get("lora_alpha")) {
                Some(s) => s
                    .trim()
                    .parse()
                    .map_err(|_| err(format!("metadata alpha {s:?} is not a number")))?,
                None => rank as f32,
            },
        };
        if !alpha.is_finite() || !(alpha > 0.0) {
            return Err(err(format!("alpha must be > 0 (got {alpha})")));
        }
        let target_modules = match file.metadata.get("target_modules") {
            Some(s) => s
                .split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            None => modules.iter().map(|m| m.target.clone()).collect(),
        };
        modules.sort_by(|x, y| {
            (x.layer.unwrap_or(usize::MAX), &x.target)
                .cmp(&(y.layer.unwrap_or(usize::MAX), &y.target))
        });
        Ok(LoraAdapter {
            name: name.to_string(),
            rank,
            alpha,
            scaling: alpha / rank as f32,
            target_modules,
            modules,
            skipped_experts,
        })
    }
}
