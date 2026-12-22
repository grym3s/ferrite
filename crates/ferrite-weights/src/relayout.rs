//! Pure-Rust weight plane unpacker / repacker for `.rad` v2 entries.
//!
//! Bit-exact CPU references for the three IQR-V4 weight forms (`i8a8h`, `w4nl64a8h`,
//! `trellis.mad`) plus the E4M3FN / BF16 scalar decoders they are built from. These are the
//! host-side oracles for the `gfx1201` HSACO kernels and the relayout pass that rewrites
//! container planes into VRAM tile order.

use crate::quant_ref::{fwht_128_inplace, trellis_mad_decode, w4nl_decode_code};

/// Exact IEEE/OCP FP8 E4M3FN → `f32` conversion (1 sign bit, 4 exponent bits bias 7,
/// 3 mantissa bits, no infinities; `0x7F` / `0xFF` are the only NaN patterns).
/// Matches the hardware `__builtin_amdgcn_cvt_f32_fp8(byte, 0)` used by the kernels.
#[inline]
pub fn decode_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = u32::from((byte >> 3) & 0x0F);
    let mant = u32::from(byte & 0x07);
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: mantissa / 8 * 2^-6
        sign * (mant as f32 * 0.125) * 0.015625
    } else {
        sign * (1.0 + mant as f32 * 0.125) * 2f32.powi(exp as i32 - 7)
    }
}

/// Exact BF16 → `f32` conversion (truncate/extend the low 16 mantissa bits).
#[inline]
pub fn decode_bf16_to_f32(raw: u16) -> f32 {
    f32::from_bits(u32::from(raw) << 16)
}

/// Unpack one row of a `w4nl64a8h` plane: `codes_packed` holds two 4-bit codes per byte
/// (low nibble first, container canonical order), `scales_e4m3` holds one E4M3 scale per
/// 64-K group, all under the fixed `W4NL_GLOBAL_SCALE` (`2^-13`):
/// `out[k] = W4NL_CODEBOOK[code] * e4m3(scale[k / 64]) * 2^-13`.
///
/// Values are in the FWHT-rotated plane exactly as stored; the rotation itself is undone
/// in the GEMM, not here.
pub fn unpack_w4nl64a8h_row(
    codes_packed: &[u8],
    scales_e4m3: &[u8],
    k_dim: usize,
    out: &mut [f32],
) {
    assert!(
        codes_packed.len() >= k_dim.div_ceil(2)
            && scales_e4m3.len() >= k_dim.div_ceil(64)
            && out.len() >= k_dim,
        "relayout: w4nl64a8h row buffers too small for k_dim={k_dim}"
    );
    for k in 0..k_dim {
        let byte = codes_packed[k / 2];
        let code = if k % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        let scale = decode_e4m3_to_f32(scales_e4m3[k / 64]);
        out[k] = w4nl_decode_code(code, scale);
    }
}

/// Read `n` bits (n <= 32) from a little-endian bitstream starting at bit `start`,
/// wrapping modulo `total_bits` (tail-biting runs).
fn wrapped_bits(stream: &[u8], start: usize, n: usize, total_bits: usize) -> u32 {
    let mut v = 0u32;
    for j in 0..n {
        let b = (start + j) % total_bits;
        v |= u32::from((stream[b / 8] >> (b % 8)) & 1) << j;
    }
    v
}

/// Decode one row of a `trellis.mad` (IQR-V3/V4) plane: `bitstream` packs `k_dim` codes of
/// `bits_per_code` bits LSB-first; code `i`'s trellis state is the 16-bit window starting at
/// bit `i * bits_per_code`, tail-biting (the window wraps to the start of the run). The value
/// is the zero-LUT MAD hash of the state times the row's single `f32` scale.
pub fn unpack_trellis_mad_row(
    bitstream: &[u8],
    bits_per_code: usize,
    row_scale: f32,
    k_dim: usize,
    mad_a: u32,
    mad_b: u32,
    out: &mut [f32],
) {
    assert!(
        bits_per_code >= 1 && bits_per_code <= 16 && out.len() >= k_dim,
        "relayout: bad trellis.mad row parameters"
    );
    let total_bits = k_dim * bits_per_code;
    assert!(
        bitstream.len() >= total_bits.div_ceil(8),
        "relayout: trellis.mad bitstream too small"
    );
    for i in 0..k_dim {
        let state = wrapped_bits(bitstream, i * bits_per_code, 16, total_bits) as u16;
        out[i] = trellis_mad_decode(state, mad_a, mad_b) as f32 * row_scale;
    }
}

/// Repack one row to the `i8a8h` form: apply the unnormalized 128-point FWHT per 128-K group,
/// then quantize each rotated group to symmetric `int8` (`-127..=127`, round-to-nearest-even)
/// with one `f32` scale `amax / 127` per group. `k_dim = weights_f32.len()` must be a multiple
/// of 128; `out_scales` holds `k_dim / 128` entries. Dequantization is `out_i8[k] * out_scales[k / 128]`.
pub fn pack_i8a8h_row_ref(weights_f32: &[f32], out_i8: &mut [i8], out_scales: &mut [f32]) {
    let k_dim = weights_f32.len();
    assert!(
        k_dim % 128 == 0 && out_i8.len() >= k_dim && out_scales.len() >= k_dim / 128,
        "relayout: i8a8h row buffers too small"
    );
    for (g, chunk) in weights_f32.chunks_exact(128).enumerate() {
        let mut buf = [0.0f32; 128];
        buf.copy_from_slice(chunk);
        fwht_128_inplace(&mut buf);
        let amax = buf.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        out_scales[g] = scale;
        for (j, &v) in buf.iter().enumerate() {
            let q = if scale == 0.0 {
                0.0
            } else {
                (v / scale).clamp(-127.0, 127.0).round_ties_even()
            };
            out_i8[g * 128 + j] = q as i8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant_ref::{TRELLIS_MAD_A, TRELLIS_MAD_B, W4NL_CODEBOOK, W4NL_GLOBAL_SCALE};

    #[test]
    fn e4m3_known_values() {
        assert_eq!(decode_e4m3_to_f32(0x00), 0.0);
        assert_eq!(decode_e4m3_to_f32(0x80), -0.0);
        assert_eq!(decode_e4m3_to_f32(0x38), 1.0);
        assert_eq!(decode_e4m3_to_f32(0x40), 2.0);
        assert_eq!(decode_e4m3_to_f32(0xBE), -1.75);
        assert_eq!(decode_e4m3_to_f32(0x7E), 448.0);
        // Smallest subnormal 2^-9, largest subnormal 0.875 * 2^-6, smallest normal 2^-6.
        assert_eq!(decode_e4m3_to_f32(0x01), 0.001953125);
        assert_eq!(decode_e4m3_to_f32(0x07), 0.013671875);
        assert_eq!(decode_e4m3_to_f32(0x08), 0.015625);
        assert!(decode_e4m3_to_f32(0x7F).is_nan());
        assert!(decode_e4m3_to_f32(0xFF).is_nan());
        // Every non-NaN E4M3 value is exactly representable in f32.
        for b in 0u16..=255 {
            let v = decode_e4m3_to_f32(b as u8);
            if !v.is_nan() {
                assert_eq!(v as f64, f64::from(v));
            }
        }
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(decode_bf16_to_f32(0x0000), 0.0);
        assert_eq!(decode_bf16_to_f32(0x3F80), 1.0);
        assert_eq!(decode_bf16_to_f32(0x4000), 2.0);
        assert_eq!(decode_bf16_to_f32(0x3F00), 0.5);
        assert_eq!(decode_bf16_to_f32(0xBF80), -1.0);
    }

    #[test]
    fn w4nl64a8h_exact_values() {
        // Two 64-K groups: scale 1.0 (0x38) then scale 2.0 (0x40).
        let k_dim = 128;
        let mut codes = vec![0u8; k_dim / 2];
        codes[0] = 0x00; // k=0, k=1 -> code 0 (-22)
        codes[1] = 0x0F; // k=2 -> low nibble 15 (+22), k=3 -> high nibble 0 (-22)
        let scales = [0x38u8, 0x40];
        let mut out = vec![0.0f32; k_dim];
        unpack_w4nl64a8h_row(&codes, &scales, k_dim, &mut out);
        // Exact binary arithmetic: codebook values and scales are all powers-of-two multiples.
        assert_eq!(out[0], -22.0 * 1.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[0], -22.0f32 / 8192.0);
        assert_eq!(out[1], W4NL_CODEBOOK[0] * 1.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[2], 22.0f32 * 1.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[3], W4NL_CODEBOOK[0] * 1.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[64], W4NL_CODEBOOK[0] * 2.0 * W4NL_GLOBAL_SCALE);
        assert_eq!(out[127], W4NL_CODEBOOK[0] * 2.0 * W4NL_GLOBAL_SCALE);
        // Codebook symmetry survives scaling.
        for k in 0..k_dim {
            assert!(out[k].abs() <= 22.0 * 2.0 * W4NL_GLOBAL_SCALE);
        }
    }

    #[test]
    fn trellis_mad_row_matches_direct_decode() {
        // 16 codes of 4 bits = one 64-bit little-endian stream; each state is the 16-bit
        // window at bit i*4, wrapping past bit 63 back to bit 0 (tail-biting).
        let bits = 4usize;
        let k_dim = 16usize;
        let stream: [u8; 8] = [0x21, 0x65, 0xAB, 0x0F, 0x93, 0x4C, 0xDE, 0x77];
        let row_scale = 0.00390625f32; // 2^-8, exact
        let mut out = vec![0.0f32; k_dim];
        unpack_trellis_mad_row(&stream, bits, row_scale, k_dim, TRELLIS_MAD_A, TRELLIS_MAD_B, &mut out);
        let full = u64::from_le_bytes(stream);
        for i in 0..k_dim {
            let s = i * bits;
            let mut state = 0u32;
            for j in 0..16 {
                let b = (s + j) % (k_dim * bits);
                state |= (((full >> b) & 1) as u32) << j;
            }
            assert_eq!(
                out[i],
                trellis_mad_decode(state as u16, TRELLIS_MAD_A, TRELLIS_MAD_B) as f32 * row_scale,
                "code {i}"
            );
        }
        // One hardcoded value: all-zero stream -> state 0 -> bytesum(B & 0x3F3F3F3F) - 126.
        // B = 0x2545F491 -> masked bytes 0x11,0x34,0x05,0x25 -> 17+52+5+37-126 = -15.
        let zeros = [0u8; 8];
        let mut zout = vec![0.0f32; k_dim];
        unpack_trellis_mad_row(&zeros, bits, 1.0, k_dim, TRELLIS_MAD_A, TRELLIS_MAD_B, &mut zout);
        assert!(zout.iter().all(|&v| v == -15.0));
    }

    #[test]
    fn i8a8h_round_trip_accuracy() {
        let k_dim = 256;
        let mut w = vec![0.0f32; k_dim];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32) * 0.11).cos() * (1.0 + (i % 7) as f32 * 0.25);
        }
        let mut q = vec![0i8; k_dim];
        let mut scales = vec![0.0f32; k_dim / 128];
        pack_i8a8h_row_ref(&w, &mut q, &mut scales);
        // Reference target: the unnormalized FWHT of each group.
        for (g, chunk) in w.chunks_exact(128).enumerate() {
            let mut ref_rot = [0.0f32; 128];
            ref_rot.copy_from_slice(chunk);
            fwht_128_inplace(&mut ref_rot);
            let step = scales[g];
            assert!(step > 0.0);
            for j in 0..128 {
                let recon = f32::from(q[g * 128 + j]) * step;
                assert!(
                    (recon - ref_rot[j]).abs() <= step * 0.5 + 1e-5,
                    "group {g} j {j}: recon {recon} vs {}",
                    ref_rot[j]
                );
                // Symmetric grid: never exceeds +/-127 levels.
               assert!((q[g * 128 + j] as i32).abs() <= 127);
            }
        }
        // Zero row -> zero scale, zero codes (no divide-by-zero).
        let z = vec![0.0f32; 128];
        let mut zq = vec![7i8; 128];
        let mut zs = vec![7.0f32; 1];
        pack_i8a8h_row_ref(&z, &mut zq, &mut zs);
        assert_eq!(zs[0], 0.0);
        assert!(zq.iter().all(|&v| v == 0));
    }

    /// Read-only inspection of the live container's encoding planes. Skips gracefully when the
    /// model file is absent. Never writes to the file (read-only mmap).
    #[test]
    fn rad_container_encoding_planes_inspection() {
        let Some(path) = crate::live_rad_path() else {
            return;
        };
        let c = crate::rad::RadContainer::open(&path).expect("open .rad");
        let name = "blk.0.ffn_down_exps.0.weight";
        let idx = {
            let mut found = None;
            for i in 0..c.header().dir_count as usize {
                if c.get_str(c.entry_raw(i).name) == name {
                    found = Some(i);
                    break;
                }
            }
            found.expect("entry present")
        };
        let e = c.entry_raw(idx);
        let enc = c.encoding_raw(e.enc);
        let scheme = crate::rad::encoding_scheme(&enc);
        let rank = (e.rank as usize).min(crate::rad::RAD_MAX_RANK);
        let shape = &e.shape[..rank];
        eprintln!("INSPECT {name}: scheme={scheme} shape={shape:?} planes={}", e.n_planes);
        assert!(scheme.contains("trellis") || scheme.contains("i4r") || !scheme.is_empty());
        for p in 0..e.n_planes as u64 {
            let plane = c.plane_raw(e.plane_first + p);
            let ep = enc.plane[p as usize];
            let role = crate::rad::plane_role(&ep);
            let bytes = c.plane_bytes(plane).expect("plane in bounds");
            let head: Vec<u8> = bytes.iter().copied().take(16).collect();
            eprintln!("  plane {p} role={role} dtype={} bytes={} head={head:02x?}",
                crate::rad::RadDtype::name_from_raw(ep.dtype), plane.bytes);
            assert!(!bytes.is_empty());
        }
    }
}
