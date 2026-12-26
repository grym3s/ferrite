//! Zero-master-weight RDNA 4 Stochastic FP8 LoRA side-branch & Micro-TTT support.
//!
//! Pairs with `ferrite_lora_fp8_side_branch_v1` and `ferrite_lora_fp8_ttt_update_v1`
//! in `kernels/hip/gfx1201/ferrite_lora_side_branch.hip`:
//! - Packs FWHT-128-rotated `A_rot` and unrotated `B` matrices into E4M3FN FP8
//!   bytes (`4x` less VRAM and `4x` less weight H2D/HBM traffic than FP32).
//! - Leaves configurable dynamic headroom (`FERRITE_LORA_TTT_HEADROOM`, default
//!   `2.0`) for live in-place hardware stochastic rounding updates
//!   (`v_cvt_sr_fp8_f32`) with zero FP32 master weights or optimizer states.

use crate::lora_apply::RotatedSideBranch;

/// Cooperative Wave32 FP8 LoRA side-branch forward kernel.
pub const LORA_FP8_SIDE_BRANCH_KERNEL: &str = "ferrite_lora_fp8_side_branch_v1";

/// Live in-place RDNA 4 stochastic FP8 Micro-TTT update kernel.
pub const LORA_FP8_TTT_UPDATE_KERNEL: &str = "ferrite_lora_fp8_ttt_update_v1";

/// AQL-resident pre-LM-head FP8 LoRA kernel (mutates `norm_i8`/`norm_scales` in place).
pub const LORA_FP8_PRE_LM_HEAD_KERNEL: &str = "ferrite_lora_fp8_pre_lm_head_v1";

/// VRAM-resident AQL-native multi-layer FP8 LoRA side-branch kernel (dequantizes
/// `norm_i8`/`norm_scales` directly on GPU with zero host roundtrips).
pub const LORA_FP8_RESIDENT_KERNEL: &str = "ferrite_lora_fp8_resident_v1";

/// On-card AQL-resident multi-layer residual-stream FP8 Micro-TTT kernel
/// (mutates `hc_x_bf16` in-place after `ExactQsaOutProj` on top QSA layers).
pub const LORA_FP8_RESID_TTT_KERNEL: &str = "ferrite_lora_fp8_resid_ttt_v1";

/// Top QSA transformer layers equipped with on-card AQL-resident residual FP8
/// Micro-TTT slots (`4 * 256 KiB = 1.0 MiB` inside already-carved scratch).
pub const LIVE_TTT_RESID_LAYERS: [usize; 4] = [27, 31, 35, 39];

/// Returns `true` when multi-layer on-card FP8 Micro-TTT across
/// `LIVE_TTT_RESID_LAYERS` is enabled (defaults ON whenever live TTT is
/// enabled unless `FERRITE_LORA_LIVE_MULTILAYER=0`).
pub fn lora_live_multilayer_enabled_from_env() -> bool {
    std::env::var("FERRITE_LORA_LIVE_MULTILAYER")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Maximum finite magnitude representable in OCP E4M3FN (`0x7E` = 448.0).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Default dynamic-range headroom reserved for live online Micro-TTT updates.
pub const DEFAULT_LORA_TTT_HEADROOM: f32 = 2.0;

/// Returns `true` when `FERRITE_LORA_FP8=1` is set so live LoRA serving uses
/// `ferrite_lora_fp8_side_branch_v1` (4x smaller adapter weights and cooperative
/// Wave32 dispatch) instead of FP32 `ferrite_lora_side_branch_v1`.
pub fn lora_fp8_enabled_from_env() -> bool {
    std::env::var("FERRITE_LORA_FP8")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Returns `true` when live AQL-resident pre-LM-head Micro-TTT is enabled via
/// `FERRITE_LORA_LIVE_TTT=1` (requires `FERRITE_ENABLE_LORA=1` + `FERRITE_LORA_FP8=1`).
pub fn lora_live_ttt_enabled_from_env() -> bool {
    std::env::var("FERRITE_LORA_LIVE_TTT")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Optional persistence path for the live FP8 Micro-TTT adapter
/// (`FERRITE_LORA_LIVE_PATH`).
pub fn lora_live_ttt_path_from_env() -> Option<std::path::PathBuf> {
    std::env::var("FERRITE_LORA_LIVE_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

/// Resolve the FP8 quantization headroom factor from `FERRITE_LORA_TTT_HEADROOM`
/// (clamped to `[1.0, 8.0]`, defaulting to `2.0`).
pub fn lora_ttt_headroom_from_env() -> f32 {
    std::env::var("FERRITE_LORA_TTT_HEADROOM")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(1.0, 8.0))
        .unwrap_or(DEFAULT_LORA_TTT_HEADROOM)
}

/// Decode one OCP E4M3FN byte (matching RDNA 4 `v_cvt_f32_fp8`) into `f32`.
#[inline]
pub fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return if (byte & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (-1)^s * 2^(-6) * (mant / 8)
        return sign * (mant as f32) * (1.0_f32 / 512.0_f32);
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let scale = f32::from_bits(((exp - 7 + 127) as u32) << 23);
    sign * scale * (1.0_f32 + (mant as f32) * 0.125_f32)
}

/// Encode one `f32` into OCP E4M3FN (round-to-nearest-even, clamped to +/-448.0).
#[inline]
pub fn f32_to_e4m3_rtn(val: f32) -> u8 {
    if val.is_nan() {
        return 0x7F;
    }
    let sign: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let a = val.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }
    // Search nearest representable positive E4M3 value (126 finite positive codes;
    // exact and branch-simple for host adapter packing).
    let mut best_code: u8 = 0;
    let mut best_diff = a;
    for code in 1u8..=0x7Eu8 {
        let decoded = e4m3_to_f32(code);
        let diff = (a - decoded).abs();
        if diff < best_diff || (diff == best_diff && (code & 1) == 0) {
            best_diff = diff;
            best_code = code;
        }
    }
    sign | best_code
}

/// Quantize a rotated FP32 matrix into E4M3FN bytes with a per-matrix scale.
/// `headroom` (e.g. `2.0`) reserves dynamic range for live online TTT weight growth.
pub fn quantize_matrix_e4m3(data: &[f32], headroom: f32) -> (Vec<u8>, f32) {
    let amax = data
        .iter()
        .copied()
        .fold(0.0_f32, |acc, v| acc.max(v.abs()));
    let safe_headroom = headroom.max(1.0);
    let scale = if amax > 0.0 {
        (amax * safe_headroom) / FP8_E4M3_MAX
    } else {
        1.0 / FP8_E4M3_MAX
    };
    let inv = 1.0 / scale;
    let bytes = data.iter().map(|&v| f32_to_e4m3_rtn(v * inv)).collect();
    (bytes, scale)
}

/// VRAM-resident FP8 side branch in the trunk's FWHT-128-rotated input plane.
#[derive(Clone, Debug, PartialEq)]
pub struct RotatedFp8SideBranch {
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub a_rot_fp8: Vec<u8>,
    pub b_rot_fp8: Vec<u8>,
    pub a_scale: f32,
    pub b_scale: f32,
}

impl RotatedFp8SideBranch {
    /// Pack a precomputed FP32 side branch into FP8 E4M3 (`4x` less VRAM).
    /// Use `ttt_headroom = 2.0` when enabling live online TTT so weights can
    /// grow without saturating `+/-448.0`.
    pub fn from_rotated_f32(branch: &RotatedSideBranch, ttt_headroom: f32) -> Self {
        let (a_rot_fp8, a_scale) = quantize_matrix_e4m3(&branch.a_rot.data, ttt_headroom);
        let (b_rot_fp8, b_scale) = quantize_matrix_e4m3(&branch.b_rot.data, ttt_headroom);
        Self {
            rank: branch.a_rot.rows,
            in_features: branch.a_rot.cols,
            out_features: branch.b_rot.rows,
            a_rot_fp8,
            b_rot_fp8,
            a_scale,
            b_scale,
        }
    }

    /// Total adapter weight bytes in VRAM (`A_fp8 + B_fp8`).
    pub fn vram_bytes(&self) -> usize {
        self.a_rot_fp8.len() + self.b_rot_fp8.len()
    }
}

/// CPU reference matching `ferrite_lora_fp8_side_branch_v1` exactly.
pub fn apply_fp8_side_branch(
    branch: &RotatedFp8SideBranch,
    scaling: f32,
    x_rot: &[f32],
    out_delta: &mut [f32],
) {
    debug_assert_eq!(x_rot.len(), branch.in_features);
    debug_assert_eq!(out_delta.len(), branch.out_features);
    let mut down = vec![0.0_f32; branch.rank];
    for r in 0..branch.rank {
        let row = &branch.a_rot_fp8[r * branch.in_features..(r + 1) * branch.in_features];
        let mut acc = 0.0_f32;
        for (c, &b) in row.iter().enumerate() {
            acc += e4m3_to_f32(b) * x_rot[c];
        }
        down[r] = acc * branch.a_scale;
    }
    let out_gain = scaling * branch.b_scale;
    for o in 0..branch.out_features {
        let row = &branch.b_rot_fp8[o * branch.rank..(o + 1) * branch.rank];
        let mut acc = 0.0_f32;
        for (r, &b) in row.iter().enumerate() {
            acc += e4m3_to_f32(b) * down[r];
        }
        out_delta[o] += out_gain * acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora::{LoraMatrix, LoraModule};
    use crate::lora_apply::{apply_side_branch, precompute_side_branch};

    #[test]
    fn e4m3_codec_roundtrips_exact_grid_points() {
        for &v in &[0.0_f32, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5, 2.0, 16.0, 448.0, -448.0] {
            let enc = f32_to_e4m3_rtn(v);
            let dec = e4m3_to_f32(enc);
            assert!((dec - v).abs() <= 1e-6, "v={v} enc={enc:#x} dec={dec}");
        }
        assert_eq!(f32_to_e4m3_rtn(999.0), 0x7E);
        assert_eq!(f32_to_e4m3_rtn(-999.0), 0xFE);
    }

    #[test]
    fn fp8_rotated_side_branch_matches_f32_and_cuts_vram_4x() {
        let rank = 16usize;
        let in_f = 256usize;
        let out_f = 256usize;
        let mut a = vec![0.0_f32; rank * in_f];
        let mut b = vec![0.0_f32; out_f * rank];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.015;
        }
        for (i, v) in b.iter_mut().enumerate() {
            *v = ((i % 31) as f32 - 15.0) * 0.015;
        }
        let module = LoraModule {
            target: "model.layers.0.self_attn.q_proj".into(),
            trunk_tensor: "attn_qg".into(),
            layer: Some(0),
            a: LoraMatrix::new(rank, in_f, a),
            b: LoraMatrix::new(out_f, rank, b),
            rotated: true,
        };
        let rot_f32 = precompute_side_branch(&module);
        let rot_fp8 = RotatedFp8SideBranch::from_rotated_f32(&rot_f32, 1.5);
        assert_eq!(
            rot_fp8.vram_bytes() * 4,
            (rot_f32.a_rot.data.len() + rot_f32.b_rot.data.len()) * 4
        );

        let x_rot: Vec<f32> = (0..in_f).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let mut y_f32 = vec![0.0_f32; out_f];
        let mut y_fp8 = vec![0.0_f32; out_f];
        apply_side_branch(&rot_f32, 2.0, &x_rot, &mut y_f32);
        apply_fp8_side_branch(&rot_fp8, 2.0, &x_rot, &mut y_fp8);

        let num: f64 = y_f32
            .iter()
            .zip(&y_fp8)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum();
        let den: f64 = y_f32.iter().map(|a| (*a as f64).powi(2)).sum();
        let rel_l2 = (num / den.max(1e-12)).sqrt();
        assert!(rel_l2 < 0.05, "FP8 rotated side-branch rel_l2 too large: {rel_l2}");
    }

    #[test]
    fn full_40_layer_qwen4_rank16_fp8_adapter_fits_under_16_mib() {
        let fp32_bytes = 40usize * 4 * (2 * 2048 * 16) * 4;
        let fp8_bytes = 40usize * 4 * (2 * 2048 * 16);
        assert_eq!(fp32_bytes, fp8_bytes * 4);
        assert!(fp8_bytes < 16 * 1024 * 1024);
    }

    #[test]
    fn property_e4m3_codec_exhaustive_256_codes_and_special_values() {
        // Exhaustively check all 256 byte patterns: finite codes roundtrip identically!
        for b in 0u8..=255u8 {
            let dec = e4m3_to_f32(b);
            if (b & 0x7F) == 0x7F {
                assert!(dec.is_nan(), "0x{b:02x} must decode to NaN");
            } else {
                assert!(dec.is_finite() && dec.abs() <= FP8_E4M3_MAX);
                let re = f32_to_e4m3_rtn(dec);
                assert_eq!(re, b, "non-idempotent E4M3 roundtrip for 0x{b:02x} (dec={dec})");
            }
        }
        assert_eq!(f32_to_e4m3_rtn(f32::NAN), 0x7F);
        assert_eq!(f32_to_e4m3_rtn(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_e4m3_rtn(f32::NEG_INFINITY), 0xFE);
    }
}
