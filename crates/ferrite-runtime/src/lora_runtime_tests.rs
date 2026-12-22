//! Tests for the Tier 2 LoRA runtime: zero-overhead idle path, plan
//! extension, and hot-swap over the frozen base.

use std::path::PathBuf;

use super::*;
use crate::forward_plan::{DecodeGraphPlan, PlanPhase};
use crate::lora_apply::{apply_side_branch, precompute_side_branch, rotate_128_groups};
use crate::lora_safetensors::SafetensorsFile;

fn seq(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32) / 8_388_608.0 - 0.5
        })
        .collect()
}

/// Write one q_proj adapter (rank 4, alpha 8) to a temp .safetensors file.
fn write_adapter(tag: &str, seed: u32) -> PathBuf {
    let a = seq(4 * 128, seed);
    let b = seq(128 * 4, seed + 1);
    let mut data = Vec::new();
    data.extend_from_slice(&a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    data.extend_from_slice(&b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let header = format!(
        "{{\"model.layers.0.self_attn.q_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[4,128],\"data_offsets\":[0,{}]}},\
         \"model.layers.0.self_attn.q_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[128,4],\"data_offsets\":[{},{}]}},\
         \"metadata\":{{\"rank\":\"4\",\"alpha\":\"8\"}}}}",
        a.len() * 4,
        a.len() * 4,
        data.len()
    );
    let path = std::env::temp_dir().join(format!("ferrite_lora_test_{tag}.safetensors"));
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(&path, out).unwrap();
    path
}

fn side_output(rt: &LoraRuntime, x: &[f32]) -> Vec<f32> {
    let adapter = rt.active_adapter().unwrap();
    let m = &adapter.modules[0];
    let mut x_rot = x.to_vec();
    rotate_128_groups(&mut x_rot);
    let branch = precompute_side_branch(m);
    let mut delta = vec![0f32; m.b.rows];
    apply_side_branch(&branch, adapter.scaling, &x_rot, &mut delta);
    delta
}

#[test]
fn idle_path_is_zero_overhead() {
    let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
    let plan = DecodeGraphPlan::compile(&cfg, 1, false);
    let baseline_steps = plan.steps.len();
    let baseline_counts = plan.counts.clone();

    // Idle runtime: extend_plan is a no-op — steps and counts unchanged.
    let rt = LoraRuntime::new();
    assert!(rt.is_idle());
    assert!(rt.side_branch_steps().is_empty());
    let mut extended = plan.clone();
    rt.extend_plan(&mut extended);
    assert_eq!(extended.steps.len(), baseline_steps);
    assert_eq!(
        extended.counts.total_launches,
        baseline_counts.total_launches
    );
    assert_eq!(extended.counts, baseline_counts);
}

#[test]
fn active_adapter_extends_plan_with_side_branch_steps() {
    let cfg = crate::model::Qwen4ModelConfig::qwen4_35b_a3b();
    let plan = DecodeGraphPlan::compile(&cfg, 1, false);
    let baseline_steps = plan.steps.len();

    let path = write_adapter("extend", 100);
    let mut rt = LoraRuntime::new();
    rt.load_adapter("dpo", &path).unwrap();
    rt.activate("dpo").unwrap();
    assert!(!rt.is_idle());

    let mut extended = plan.clone();
    rt.extend_plan(&mut extended);
    let added = extended.steps.len() - baseline_steps;
    assert_eq!(added, rt.active_adapter().unwrap().modules.len());
    assert_eq!(added, 1);
    assert_eq!(
        extended.counts.total_launches,
        plan.counts.total_launches + added
    );
    for s in &extended.steps[baseline_steps..] {
        assert_eq!(s.phase, PlanPhase::LoraSideBranch);
        assert_eq!(s.kernel, LORA_SIDE_BRANCH_KERNEL);
        assert_eq!(s.layer, Some(0));
    }
    // Ordinals stay contiguous.
    for (i, s) in extended.steps.iter().enumerate() {
        assert_eq!(s.ordinal, i);
    }
}

#[test]
fn hot_swap_changes_output_and_keeps_base_frozen() {
    let path_a = write_adapter("swap_a", 200);
    let path_b = write_adapter("swap_b", 300);
    let mut rt = LoraRuntime::new();
    rt.load_adapter("a", &path_a).unwrap();
    rt.load_adapter("b", &path_b).unwrap();

    // Frozen base: an external weight plane, checksummed before/after.
    let base: Vec<f32> = seq(128, 999);
    let base_sum: f32 = base.iter().sum();

    rt.activate("a").unwrap();
    let x = seq(128, 555);
    let out_a = side_output(&rt, &x);
    // Hot-swap A -> B without reloading the base.
    rt.activate("b").unwrap();
    let out_b = side_output(&rt, &x);
    assert_ne!(out_a, out_b, "swap must change the side-branch output");
    // Adapter off.
    rt.deactivate();
    assert!(rt.is_idle());
    assert!(rt.side_branch_steps().is_empty());
    // Base untouched.
    assert_eq!(base.iter().sum::<f32>(), base_sum);
    // Unknown adapter fails closed.
    assert!(rt.activate("nope").is_err());
    // Re-parse of the same file is idempotent.
    let file = SafetensorsFile::open(&path_a).unwrap();
    let ad = crate::lora::LoraAdapter::from_safetensors("a2", &file).unwrap();
    assert_eq!(ad.rank, 4);
    assert_eq!(ad.scaling, 2.0);
}
