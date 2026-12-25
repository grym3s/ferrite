//! Tests for the Tier 2 LoRA side-branch math: the rotated apply must
//! equal the FWHT-128 rotation of the logical-basis reference.

use super::*;
use crate::lora::{LoraMatrix, LoraModule};

fn seq(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32) / 8_388_608.0 - 0.5
        })
        .collect()
}

fn test_module(rotated: bool) -> LoraModule {
    LoraModule {
        target: "model.layers.0.self_attn.q_proj".into(),
        trunk_tensor: "attn_qg".into(),
        layer: Some(0),
        a: LoraMatrix::new(4, 128, seq(4 * 128, 11)),
        b: LoraMatrix::new(128, 4, seq(128 * 4, 22)),
        rotated,
    }
}

#[test]
fn fwht_128_is_its_own_inverse_up_to_128() {
    // H H = 128 I: rotating twice scales by 128.
    let mut x = seq(128, 7);
    let orig = x.clone();
    rotate_128_groups(&mut x);
    rotate_128_groups(&mut x);
    for (a, b) in x.iter().zip(orig.iter()) {
        assert!(
            (a - 128.0 * b).abs() < 1e-3,
            "H H != 128 I: {a} vs {}",
            128.0 * b
        );
    }
}

#[test]
fn rotated_side_branch_matches_reference() {
    let m = test_module(true);
    let scaling = 2.0f32;
    let x = seq(128, 33);
    // Rotated input plane.
    let mut x_rot = x.clone();
    rotate_128_groups(&mut x_rot);

    let branch = precompute_side_branch(&m);
    assert_eq!(branch.b_rot, m.b, "B stays unrotated in logical output space");
    let mut delta = vec![0f32; 128];
    apply_side_branch(&branch, scaling, &x_rot, &mut delta);

    // Reference: logical-basis delta directly (W_rot * x_rot = W * x outputs
    // unrotated logical-basis trunk activations).
    let mut delta_ref = vec![0f32; 128];
    apply_reference(&m, scaling, &x, &mut delta_ref);

    for (a, b) in delta.iter().zip(delta_ref.iter()) {
        let tol = 5e-5 * b.abs().max(1.0);
        assert!((a - b).abs() < tol, "side-branch delta {a} != reference {b}");
    }
    // The delta is non-trivial (not all zeros).
    assert!(delta.iter().any(|v| v.abs() > 1e-6));
}

#[test]
fn non_rotated_module_passes_through() {
    let m = test_module(false);
    let scaling = 0.5f32;
    let x = seq(128, 44);
    let branch = precompute_side_branch(&m);
    assert_eq!(branch.a_rot, m.a);
    assert_eq!(branch.b_rot, m.b);
    let mut delta = vec![0f32; 128];
    apply_side_branch(&branch, scaling, &x, &mut delta);
    let mut ref_delta = vec![0f32; 128];
    apply_reference(&m, scaling, &x, &mut ref_delta);
    for (a, b) in delta.iter().zip(ref_delta.iter()) {
        let tol = 1e-6 * b.abs().max(1.0);
        assert!((a - b).abs() < tol, "{a} != {b}");
    }
}

#[test]
fn vram_footprint_is_a_plus_b_bytes() {
    let m = test_module(true);
    let fp = LoraVramFootprint::of(&m);
    assert_eq!(fp.a_bytes, 4 * 128 * 4);
    assert_eq!(fp.b_bytes, 128 * 4 * 4);
    assert_eq!(fp.total_bytes(), fp.a_bytes + fp.b_bytes);
}
