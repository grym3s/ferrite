//! Ferrite v0.3 Tier 2 — LoRA side-branch math: the VRAM delta over the
//! frozen base weights.
//!
//! Every mapped trunk projection lives in the FWHT-128-rotated plane, so
//! the adapter's logical-basis A / B matrices are pre-rotated at load time
//! with the trunk's own [`fwht_128_inplace`] math
//! ([`precompute_side_branch`]: A_rot = A H / 128 per 128-group of rows,
//! B_rot = H B per 128-group of columns). The runtime apply is then two
//! GEMVs — `down = A_rot @ x_rot`, `delta = scaling * (B_rot @ down)` —
//! with the delta landing in the rotated plane exactly like the base
//! weights it folds into. With H H = 128 I this equals
//! `H (scaling * B A x)`, i.e. the logical-basis delta rotated.

use ferrite_weights::fwht_128_inplace;

use crate::lora::{LoraMatrix, LoraModule};

#[cfg(test)]
#[path = "lora_apply_tests.rs"]
mod tests;

/// Rotate one vector per 128-element group with the trunk's unnormalized
/// FWHT-128 (`H_128 * x`, `H H = 128 I`). `len % 128 == 0` required.
pub fn rotate_128_groups(x: &mut [f32]) {
    debug_assert!(x.len() % 128 == 0);
    for group in x.chunks_exact_mut(128) {
        let mut buf = [0f32; 128];
        buf.copy_from_slice(group);
        fwht_128_inplace(&mut buf);
        group.copy_from_slice(&buf);
    }
}

/// The pre-rotated side branch of one adapter module (VRAM-resident).
#[derive(Clone, Debug, PartialEq)]
pub struct RotatedSideBranch {
    /// A_rot = A H / 128 — [rank, in_features], rows rotated per
    /// 128-group with the inverse-rotation factor folded in.
    pub a_rot: LoraMatrix,
    /// B_rot = H B — [out_features, rank], columns rotated per 128-group.
    pub b_rot: LoraMatrix,
}

/// Pre-rotate one module's logical-basis A / B into the trunk's
/// FWHT-128-rotated plane. The 1/128 inverse-rotation factor (H H = 128 I)
/// is folded into A_rot here, so the runtime apply is a plain GEMV pair.
/// Non-rotated modules pass through unchanged.
pub fn precompute_side_branch(module: &LoraModule) -> RotatedSideBranch {
    if !module.rotated {
        return RotatedSideBranch {
            a_rot: module.a.clone(),
            b_rot: module.b.clone(),
        };
    }
    let mut a_rot = module.a.clone();
    for row in a_rot.data.chunks_exact_mut(module.a.cols) {
        rotate_128_groups(row);
        for v in row.iter_mut() {
            *v /= 128.0;
        }
    }
    let mut b_rot = module.b.clone();
    for c in 0..module.b.cols {
        // Rotate column c (length out) in place.
        let mut col = vec![0f32; module.b.rows];
        for r in 0..module.b.rows {
            col[r] = module.b.data[r * module.b.cols + c];
        }
        rotate_128_groups(&mut col);
        for r in 0..module.b.rows {
            b_rot.data[r * module.b.cols + c] = col[r];
        }
    }
    RotatedSideBranch { a_rot, b_rot }
}

/// Apply the side branch: `down = A_rot @ x_rot`,
/// `delta = scaling * (B_rot @ down)`. `x_rot` is the rotated input
/// activation (length = A.cols); `out_delta` receives the rotated delta
/// (length = B.rows) and is accumulated into.
pub fn apply_side_branch(
    branch: &RotatedSideBranch,
    scaling: f32,
    x_rot: &[f32],
    out_delta: &mut [f32],
) {
    debug_assert_eq!(x_rot.len(), branch.a_rot.cols);
    debug_assert_eq!(out_delta.len(), branch.b_rot.rows);
    let mut down = vec![0f32; branch.a_rot.rows];
    for r in 0..branch.a_rot.rows {
        let mut acc = 0f32;
        for c in 0..branch.a_rot.cols {
            acc += branch.a_rot.at(r, c) * x_rot[c];
        }
        down[r] = acc;
    }
    for o in 0..branch.b_rot.rows {
        let mut acc = 0f32;
        for j in 0..branch.b_rot.cols {
            acc += branch.b_rot.at(o, j) * down[j];
        }
        out_delta[o] += scaling * acc;
    }
}

/// Reference side branch in the logical basis:
/// `delta = scaling * B @ (A @ x)`. Used by the tests to validate the
/// rotated path (the rotated delta must equal H applied to this).
pub fn apply_reference(module: &LoraModule, scaling: f32, x: &[f32], out_delta: &mut [f32]) {
    debug_assert_eq!(x.len(), module.a.cols);
    debug_assert_eq!(out_delta.len(), module.b.rows);
    let mut down = vec![0f32; module.a.rows];
    for r in 0..module.a.rows {
        let mut acc = 0f32;
        for c in 0..module.a.cols {
            acc += module.a.at(r, c) * x[c];
        }
        down[r] = acc;
    }
    for o in 0..module.b.rows {
        let mut acc = 0f32;
        for j in 0..module.b.cols {
            acc += module.b.at(o, j) * down[j];
        }
        out_delta[o] += scaling * acc;
    }
}

/// VRAM footprint of one module's side branch (the delta over the frozen
/// base): the A + B tensor bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoraVramFootprint {
    pub a_bytes: usize,
    pub b_bytes: usize,
}

impl LoraVramFootprint {
    pub fn of(module: &LoraModule) -> Self {
        Self {
            a_bytes: module.a.data.len() * 4,
            b_bytes: module.b.data.len() * 4,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.a_bytes + self.b_bytes
    }
}
