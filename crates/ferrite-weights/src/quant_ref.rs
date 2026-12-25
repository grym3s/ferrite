//! Bit-exact CPU reference decoders for IQR-V4 (`TrellisMad`),
//! `w4nl64a8h` (16-entry E4M3 Lloyd codebook), and `FWHT-128` Sylvester Hadamard.
//!
//! Used for unit-testing GPU kernels and verifying numerical parity before live runs.

/// Default 24-bit MAD multiplier in `TrellisMad`.
pub const TRELLIS_MAD_A: u32 = 0x00B5_297B;
/// Default 32-bit MAD addend in `TrellisMad`.
pub const TRELLIS_MAD_B: u32 = 0x2545_F491;

/// Fixed global scale2 for `w4nl64a8h`: `2^-13` (`docs/MOE-W4.md:113`).
pub const W4NL_GLOBAL_SCALE: f32 = 0.0001220703125;

/// 16-entry symmetric E4M3-exact Lloyd codebook for `w4nl64a8h` (`docs/MOE-W4.md:115`).
pub const W4NL_CODEBOOK: [f32; 16] = [
    -22.0, -18.0, -14.0, -11.0, -8.0, -5.5, -3.25, -1.125,
     1.125,  3.25,  5.5,  8.0, 11.0, 14.0, 18.0, 22.0,
];

/// Decode a 16-bit tail-biting trellis state `st` using the zero-LUT MAD hash:
/// `h = (umul24(st, A) + B) & 0x3F3F3F3F`, `q = bytesum(h) - 126` in `[-126, 126]`.
#[inline]
pub const fn trellis_mad_decode(st: u16, a: u32, b: u32) -> i32 {
    let prod = ((st as u32) & 0x00FF_FFFF).wrapping_mul(a & 0x00FF_FFFF);
    let h = prod.wrapping_add(b) & 0x3F3F_3F3F;
    let b0 = (h & 0xFF) as i32;
    let b1 = ((h >> 8) & 0xFF) as i32;
    let b2 = ((h >> 16) & 0xFF) as i32;
    let b3 = ((h >> 24) & 0xFF) as i32;
    (b0 + b1 + b2 + b3) - 126
}

/// Decode a 4-bit `w4nl64a8h` code with its per-64-K E4M3 scale (already converted to `f32`).
#[inline]
pub fn w4nl_decode_code(code: u8, group_scale_e4m3_as_f32: f32) -> f32 {
    W4NL_CODEBOOK[(code & 0x0F) as usize] * group_scale_e4m3_as_f32 * W4NL_GLOBAL_SCALE
}

/// `tcq_rows` for the live `TrellisU5` dense-trunk entries: one tail-biting
/// trellis run per 256 output rows (`.rad` `trellis` plane `block=(256, 1)`).
pub const TRELLIS_U5_RUN_ROWS: usize = 256;

/// Codes covering one 16-bit trellis state: `ceil(16 / 5) = 4`.
pub const TRELLIS_U5_CODES_PER_STATE: usize = 4;

/// Read 5 bits LSB-first at absolute bit position `pos` of a little-endian
/// bitstream (matches `lq::rad_load_bits` for a `u5` plane).
#[inline]
fn read_u5_le(bits: &[u8], pos: usize) -> u32 {
    let byte = pos / 8;
    let sh = pos % 8;
    let hi = if byte + 1 < bits.len() { bits[byte + 1] } else { 0 };
    let raw = u32::from(bits[byte]) | (u32::from(hi) << 8);
    (raw >> sh) & 31
}

/// Decode one output row of a `TrellisU5` matrix (live IQ4R-V4 dense trunk:
/// `scheme=trellis, codes=u5, tcq=16, tcq_code=mad, tcq_rows=256, scale=f32`
/// one per row, `scale.col == 1.0`) into the FWHT-128-rotated weight plane.
///
/// The trellis runs DOWN the columns (act-order GPTQ columns share one chain):
/// column `k`'s state entering `row_in_run` is
/// `((state << 5) | code(t, k)) & 0xFFFF` chained over the run's rows with a
/// tail-biting seed from the run's last `TRELLIS_U5_CODES_PER_STATE` codes.
/// Equivalently, the state is the 16 bits ending at the last bit of
/// `code(row_in_run, k)` in the column's circular run bitstream — a window
/// over the four codes at rows `row_in_run`, `-1`, `-2`, `-3` (mod run_rows).
/// The decoded value is `trellis_mad_decode(state) * row_scale`; the codes
/// store the ROTATED weights (the rotation is undone only when reading the
/// logical tensor, `lq::grid_tcq_decode`).
///
/// `run_codes` points at the first row of the row's run; `crow_bytes` is the
/// row stride in bytes (`k_dim * 5 / 8`). Verified bit-exact on the `.rad`
/// tensor planes (see tests).
pub fn unpack_trellis_u5_mad_row(
    run_codes: &[u8],
    crow_bytes: usize,
    row_in_run: usize,
    run_rows: usize,
    row_scale: f32,
    k_dim: usize,
    mad_a: u32,
    mad_b: u32,
    out: &mut [f32],
) {
    assert!(
        run_rows >= TRELLIS_U5_CODES_PER_STATE
            && row_in_run < run_rows
            && out.len() >= k_dim
            && run_codes.len() >= run_rows * crow_bytes
            && crow_bytes * 8 >= k_dim * 5,
        "quant_ref: bad TrellisU5 row parameters"
    );
    for k in 0..k_dim {
        let mut state = 0u32;
        for d in (0..TRELLIS_U5_CODES_PER_STATE).rev() {
            let r = (row_in_run + run_rows - d) % run_rows;
            let code = read_u5_le(&run_codes[r * crow_bytes..], k * 5);
            state = ((state << 5) | code) & 0xFFFF;
        }
        out[k] = trellis_mad_decode(state as u16, mad_a, mad_b) as f32 * row_scale;
    }
}

/// Unnormalized 128-point Sylvester Fast Walsh-Hadamard Transform (`H_128 * x`, `H H = 128 I`).
/// Matches `abi/rad_encoding.h` (`fwht128`): the `1/128` factor lives in the weight scale.
pub fn fwht_128_inplace(x: &mut [f32; 128]) {
    let mut step = 1usize;
    while step < 128 {
        let stride = step * 2;
        let mut base = 0usize;
        while base < 128 {
            for j in 0..step {
                let u = x[base + j];
                let v = x[base + j + step];
                x[base + j] = u + v;
                x[base + j + step] = u - v;
            }
            base += stride;
        }
        step = stride;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trellis_mad_bounds_and_symmetry() {
        let mut min_q = i32::MAX;
        let mut max_q = i32::MIN;
        for st in 0..=u16::MAX {
            let q = trellis_mad_decode(st, TRELLIS_MAD_A, TRELLIS_MAD_B);
            assert!((-126..=126).contains(&q), "out of range for st={st}: {q}");
            min_q = min_q.min(q);
            max_q = max_q.max(q);
        }
        assert!(min_q < -90 && max_q > 90);
    }

    #[test]
    fn fwht_128_is_involution_scaled_by_128() {
        let mut orig = [0.0f32; 128];
        for (i, v) in orig.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin();
        }
        let mut work = orig;
        fwht_128_inplace(&mut work);
        fwht_128_inplace(&mut work);
        for i in 0..128 {
            let diff = (work[i] / 128.0 - orig[i]).abs();
            assert!(diff < 1e-4, "index {i} diff={diff}");
        }
    }

    #[test]
    fn w4nl_codebook_is_symmetric() {
        for i in 0..8 {
            assert_eq!(W4NL_CODEBOOK[i], -W4NL_CODEBOOK[15 - i]);
        }
    }

    /// Synthetic tail-biting check: decode every row of a small run with
    /// `unpack_trellis_u5_mad_row` and compare against an independent
    /// per-column chained-state oracle (seed = run's last 4 codes).
    #[test]
    fn trellis_u5_row_matches_column_chain_oracle() {
        let run_rows = 9usize; // short last run, exercises the circular wrap
        let k_dim = 16usize;
        let crow = k_dim * 5 / 8;
        let mut codes = vec![0u8; run_rows * crow];
        let mut seed = 0x1234_5678u32;
        for b in codes.iter_mut() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = (seed & 0xFF) as u8;
        }
        let row_scale = 0.000_123f32;
        // Independent oracle: per-column chain with tail-biting seed.
        let code_at = |r: usize, k: usize| -> u32 {
            let pos = r * crow * 8 + k * 5;
            read_u5_le(&codes, pos)
        };
        for row in 0..run_rows {
            let mut out = [0.0f32; 16];
            unpack_trellis_u5_mad_row(
                &codes, crow, row, run_rows, row_scale, k_dim,
                TRELLIS_MAD_A, TRELLIS_MAD_B, &mut out,
            );
            for k in 0..k_dim {
                let mut st = 0u32;
                for t in (run_rows - 4)..run_rows {
                    st = ((st << 5) | code_at(t, k)) & 0xFFFF;
                }
                for t in 0..=row {
                    st = ((st << 5) | code_at(t, k)) & 0xFFFF;
                }
                assert_eq!(
                    out[k],
                    trellis_mad_decode(st as u16, TRELLIS_MAD_A, TRELLIS_MAD_B) as f32 * row_scale,
                    "row {row} col {k}"
                );
            }
        }
    }

    // Ground truth captured 2026-12-16 from the canonical IQR-V4 trellis +
    // FWHT-128 decoder on the REAL `.rad` planes: decode run 0 (256 rows),
    // then `fwht_inplace` per 128-K block (the logical-basis read). The Rust
    // pipeline below reproduces those f32 values bit-exactly.
    const GT_SSM_INZ_RUN_SUM: f64 = -11.756_502_208_940_22;
    const GT_SSM_INZ_SAMPLES: [(usize, usize, f32); 10] = [
        (0, 0, 0.013891186565160751),
        (0, 1, 0.010381837375462055),
        (0, 127, 0.007457374595105648),
        (0, 128, -0.027782367542386055),
        (0, 2047, -0.04949648678302765),
        (3, 5, 0.015620747581124306),
        (255, 2047, -0.0271771177649498),
        (128, 640, 0.028162267059087753),
        (7, 1024, -0.0019430611282587051),
        (200, 1900, -0.02598489820957184),
    ];
    const GT_ATTN_QG_RUN_SUM: f64 = 8.360_213_070_933_241;
    const GT_ATTN_QG_SAMPLES: [(usize, usize, f32); 10] = [
        (0, 0, -0.03167206794023514),
        (0, 1, 0.006711181253194809),
        (0, 127, -0.01719004660844803),
        (0, 128, 0.02554958313703537),
        (0, 2047, 0.02272382192313671),
        (3, 5, -0.0020642057061195374),
        (255, 2047, -0.004355982877314091),
        (128, 640, -0.011833930388092995),
        (7, 1024, -0.033568061888217926),
        (200, 1900, -0.02040754072368145),
    ];

    /// Decode run 0 of a live TrellisU5 entry and undo the rotation,
    /// reproducing `lq::grid_tcq_decode`'s logical f32 tensor exactly.
    fn decode_run0_logical(
        rad: &crate::rad::RadContainer,
        name: &str,
    ) -> Vec<[f32; 2048]> {
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .unwrap_or_else(|| panic!("entry {name} present"));
        let e = rad.entry_raw(idx);
        assert_eq!(e.shape[1], 2048, "{name} k_dim");
        assert!(e.shape[0] >= 256, "{name} holds at least one full run");
        let rows_all = e.shape[0] as usize;
        let k_dim = e.shape[1] as usize;
        let crow = k_dim * 5 / 8;
        let codes_plane = rad.plane_raw(e.plane_first);
        let scale_plane = rad.plane_raw(e.plane_first + 1);
        let codes = rad.plane_bytes(codes_plane).expect("codes plane");
        let scales = rad.plane_bytes(scale_plane).expect("scale plane");
        assert_eq!(codes.len() as usize, rows_all * crow, "{name} codes geometry");
        let run_rows = TRELLIS_U5_RUN_ROWS.min(rows_all);
        let mut out = Vec::with_capacity(run_rows);
        for row in 0..run_rows {
            let rs = f32::from_le_bytes(
                scales[row * 4..row * 4 + 4].try_into().expect("f32 scale"),
            );
            let mut v = [0.0f32; 2048];
            unpack_trellis_u5_mad_row(
                &codes[..run_rows * crow], crow, row, run_rows, rs, k_dim,
                TRELLIS_MAD_A, TRELLIS_MAD_B, &mut v,
            );
            for blk in v.chunks_exact_mut(128) {
                let mut buf = [0.0f32; 128];
                buf.copy_from_slice(blk);
                fwht_128_inplace(&mut buf);
                blk.copy_from_slice(&buf);
            }
            out.push(v);
        }
        out
    }

    fn check_run0(
        mat: &[[f32; 2048]],
        samples: &[(usize, usize, f32)],
        pinned_sum: f64,
    ) {
        for &(r, j, v) in samples {
            assert_eq!(mat[r][j].to_bits(), v.to_bits(), "sample ({r}, {j})");
        }
        let sum: f64 = mat.iter().map(|row| row.iter().map(|&x| x as f64).sum::<f64>()).sum();
        assert!((sum - pinned_sum).abs() < 1e-6, "run sum {sum} vs {pinned_sum}");
    }

    #[test]
    fn trellis_u5_ssm_inz_matches_libref_on_real_rad() {
        let Some(path) = crate::live_rad_path() else {
            return;
        };
        let rad = crate::rad::RadContainer::open(&path).expect("open live .rad");
        let idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == "blk.0.ssm_inz.weight")
            .expect("entry blk.0.ssm_inz.weight present");
        let e = rad.entry_raw(idx);
        let placement = crate::uploader::WeightPlacement {
            entry_idx: idx,
            name: "blk.0.ssm_inz.weight".to_owned(),
            layer: e.layer,
            expert: e.expert,
            tier: crate::rad::MappingTier::VramResident,
            file_offset: e.offset,
            bytes: e.bytes,
            vram_offset: Some(0),
        };
        let layout = crate::relayout_gpu::compute_plane_offsets(&rad, &placement)
            .expect("layout for blk.0.ssm_inz.weight");
        if layout.encoding_kind == crate::relayout_gpu::EncodingKind::AffineI8Bf16 {
            eprintln!(
                "skipping trellis_u5_ssm_inz_matches_libref_on_real_rad: \
                 blk.0.ssm_inz.weight is AffineI8Bf16 (not TrellisU5)"
            );
            return;
        }
        assert_eq!(
            layout.encoding_kind,
            crate::relayout_gpu::EncodingKind::TrellisU5,
            "blk.0.ssm_inz.weight expected TrellisU5"
        );
        let ssm = decode_run0_logical(&rad, "blk.0.ssm_inz.weight");
        check_run0(&ssm, &GT_SSM_INZ_SAMPLES, GT_SSM_INZ_RUN_SUM);
        let qg = decode_run0_logical(&rad, "blk.3.attn_qg.weight");
        check_run0(&qg, &GT_ATTN_QG_SAMPLES, GT_ATTN_QG_RUN_SUM);
    }
}
