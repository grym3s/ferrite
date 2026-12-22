//! Tests for the Tier 2 LoRA adapter parse/validate path (fail-closed
//! cases) over an in-memory safetensors fixture.

use super::*;
use crate::lora_safetensors::SafetensorsFile;

/// Build a minimal F32 safetensors container from (name, shape, values).
fn st_bytes(tensors: &[(&str, &[usize], &[f32])], metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut data = Vec::new();
    let mut first = true;
    for (name, shape, vals) in tensors {
        if !first {
            header.push(',');
        }
        first = false;
        let start = data.len();
        for v in *vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    if !metadata.is_empty() {
        if !first {
            header.push(',');
        }
        header.push_str("\"metadata\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!("\"{k}\":\"{v}\""));
        }
        header.push('}');
    }
    header.push('}');
    let hj = header.as_bytes();
    let mut out = Vec::new();
    out.extend_from_slice(&(hj.len() as u64).to_le_bytes());
    out.extend_from_slice(hj);
    out.extend_from_slice(&data);
    out
}

/// Deterministic pseudo-random f32 sequence (no rand dep).
fn seq(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32) / 8_388_608.0 - 0.5
        })
        .collect()
}

/// A valid 2-module adapter: q_proj (layer 0) + gate_proj (layer 1),
/// rank 4, alpha 8, plus one routed-expert target that must be skipped.
fn valid_bytes() -> Vec<u8> {
    let a0 = seq(4 * 128, 1);
    let b0 = seq(128 * 4, 2);
    let a1 = seq(4 * 128, 3);
    let b1 = seq(128 * 4, 4);
    let ae = seq(4 * 128, 5);
    let be = seq(128 * 4, 6);
    st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &a0,
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 4],
                &b0,
            ),
            ("model.layers.1.mlp.gate_proj.lora_A.weight", &[4, 128], &a1),
            ("model.layers.1.mlp.gate_proj.lora_B.weight", &[128, 4], &b1),
            (
                "model.layers.2.mlp.experts.0.gate_proj.lora_A.weight",
                &[4, 128],
                &ae,
            ),
            (
                "model.layers.2.mlp.experts.0.gate_proj.lora_B.weight",
                &[128, 4],
                &be,
            ),
        ],
        &[
            ("rank", "4"),
            ("alpha", "8"),
            ("target_modules", "q_proj,gate_proj"),
        ],
    )
}

fn parse(bytes: &[u8]) -> Result<LoraAdapter, LoraError> {
    let file = SafetensorsFile::from_bytes(bytes).unwrap();
    LoraAdapter::from_safetensors("test", &file)
}

#[test]
fn parse_valid_adapter() {
    let ad = parse(&valid_bytes()).unwrap();
    assert_eq!(ad.rank, 4);
    assert_eq!(ad.alpha, 8.0);
    assert_eq!(ad.scaling, 2.0);
    assert_eq!(ad.target_modules, vec!["q_proj", "gate_proj"]);
    assert_eq!(ad.skipped_experts, 1);
    assert_eq!(ad.modules.len(), 2);
    // Sorted by (layer, target): layer 0 q_proj first.
    assert_eq!(ad.modules[0].trunk_tensor, "attn_qg");
    assert_eq!(ad.modules[0].layer, Some(0));
    assert_eq!(ad.modules[1].trunk_tensor, "ffn_gate_up_shexp");
    assert_eq!(ad.modules[1].layer, Some(1));
    assert!(ad.modules.iter().all(|m| m.rotated));
    assert_eq!(ad.modules[0].a.rows, 4);
    assert_eq!(ad.modules[0].a.cols, 128);
    assert_eq!(ad.modules[0].b.rows, 128);
    assert_eq!(ad.modules[0].b.cols, 4);
}

#[test]
fn fail_closed_orphans() {
    // Orphan A (no B).
    let a0 = seq(4 * 128, 1);
    let bytes = st_bytes(
        &[(
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            &[4, 128],
            &a0,
        )],
        &[],
    );
    let e = parse(&bytes).unwrap_err();
    assert!(e.to_string().contains("orphan"), "{e}");
    // Orphan B (no A).
    let b0 = seq(128 * 4, 2);
    let bytes = st_bytes(
        &[(
            "model.layers.0.self_attn.q_proj.lora_B.weight",
            &[128, 4],
            &b0,
        )],
        &[],
    );
    let e = parse(&bytes).unwrap_err();
    assert!(e.to_string().contains("orphan"), "{e}");
}

#[test]
fn fail_closed_rank_mismatch() {
    // Pair-level mismatch: A [4, 128] vs B [128, 8].
    let a0 = seq(4 * 128, 1);
    let b0 = seq(128 * 8, 2);
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &a0,
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 8],
                &b0,
            ),
        ],
        &[],
    );
    assert!(
        parse(&bytes)
            .unwrap_err()
            .to_string()
            .contains("rank mismatch")
    );
    // Cross-module mismatch: rank 4 then rank 8.
    let a1 = seq(8 * 128, 3);
    let b1 = seq(128 * 8, 4);
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &seq(4 * 128, 1),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 4],
                &seq(128 * 4, 2),
            ),
            ("model.layers.1.mlp.gate_proj.lora_A.weight", &[8, 128], &a1),
            ("model.layers.1.mlp.gate_proj.lora_B.weight", &[128, 8], &b1),
        ],
        &[],
    );
    assert!(parse(&bytes).unwrap_err().to_string().contains("disagrees"));
    // Metadata rank disagrees with tensors.
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &seq(4 * 128, 1),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 4],
                &seq(128 * 4, 2),
            ),
        ],
        &[("rank", "8")],
    );
    assert!(
        parse(&bytes)
            .unwrap_err()
            .to_string()
            .contains("metadata rank")
    );
}

#[test]
fn fail_closed_unknown_target_and_dims() {
    // Unknown target module.
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.norm.lora_A.weight",
                &[4, 128],
                &seq(4 * 128, 1),
            ),
            (
                "model.layers.0.self_attn.norm.lora_B.weight",
                &[128, 4],
                &seq(128 * 4, 2),
            ),
        ],
        &[],
    );
    assert!(
        parse(&bytes)
            .unwrap_err()
            .to_string()
            .contains("unknown target")
    );
    // Rotated trunk needs in % 128 == 0 and out % 128 == 0.
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 64],
                &seq(4 * 64, 1),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[64, 4],
                &seq(64 * 4, 2),
            ),
        ],
        &[],
    );
    assert!(parse(&bytes).unwrap_err().to_string().contains("% 128"));
    // alpha <= 0.
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &seq(4 * 128, 1),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 4],
                &seq(128 * 4, 2),
            ),
        ],
        &[("alpha", "0")],
    );
    assert!(parse(&bytes).unwrap_err().to_string().contains("alpha"));
    // No lora tensors at all.
    assert!(
        parse(&st_bytes(&[], &[]))
            .unwrap_err()
            .to_string()
            .contains("no lora_A")
    );
}

#[test]
fn absent_metadata_defaults() {
    // No metadata: alpha defaults to rank (unit scaling), target_modules
    // derived from the module list.
    let bytes = st_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                &[4, 128],
                &seq(4 * 128, 1),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                &[128, 4],
                &seq(128 * 4, 2),
            ),
        ],
        &[],
    );
    let ad = parse(&bytes).unwrap();
    assert_eq!(ad.alpha, 4.0);
    assert_eq!(ad.scaling, 1.0);
    assert_eq!(ad.target_modules, vec!["model.layers.0.self_attn.q_proj"]);
}
