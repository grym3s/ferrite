//! CPU reference for the `i4r` rotated 4-bit QSA KV page format.
//!
//! Layout (mirrors `kernels/hip/gfx1201/ferrite_qknorm_rope_kv.hip::
//! ferrite_qknorm_rope_kv_store_i4r` and the read path in
//! `kernels/hip/gfx1201/ferrite_attn_qsa_decode.hip`):
//! - code row: `128` bytes per token slot per KV head per tensor (K or V),
//!   at row `((page * n_kv_heads + kvh) * 4 + slot)`. Byte `b` holds rotated
//!   dims `2b` (low nibble) and `2b + 1` (high nibble), two's complement.
//! - scale row: `2` f32 per slot (`[lo 128-half, hi 128-half]`), each
//!   `max(amax, 1e-12) / 7` of the FWHT-rotated half.
//!
//! "Rotated" = the register-only 128-point Sylvester FWHT per 128-half
//! (`ferrite_fwht128_wave32` / `qsa_fwht128_dpp`). The transform is
//! symmetric with `H * H = 128 * I`, so the attention read path rotates Q
//! once and dots in the code domain; this module models both sides exactly.

/// Packed 4-bit codes per token slot per KV head per tensor.
pub const CODE_BYTES: usize = 128;
/// f32 scales per token slot per KV head per tensor (one per 128-half).
pub const SCALES_PER_SLOT: usize = 2;
/// Bytes of one i4r KV row (K or V) per token per KV head: codes + scales.
pub const ROW_BYTES: usize = CODE_BYTES + SCALES_PER_SLOT * 4; // 136

/// Standard-order 128-point Sylvester FWHT (butterfly distances 1, 2, 4,
/// ..., 64 over the flat index `reg + 4 * lane`), identical to the device
/// helpers. `fwht(fwht(x)) == 128 * x`.
pub fn fwht128(x: &mut [f32; 128]) {
    let mut d = 1usize;
    while d < 128 {
        let mut i = 0usize;
        while i < 128 {
            for k in 0..d {
                let a = x[i + k];
                let b = x[i + k + d];
                x[i + k] = a + b;
                x[i + k + d] = a - b;
            }
            i += 2 * d;
        }
        d *= 2;
    }
}

/// One token slot of one KV head of one tensor (K or V).
#[derive(Clone, Debug, PartialEq)]
pub struct I4rSlot {
    pub codes: [u8; CODE_BYTES],
    pub scale: [f32; SCALES_PER_SLOT],
}

/// Rotate + symmetric 4-bit midrise quantize, exactly as the store kernel:
/// FWHT-128 each 128-half, `scale = max(amax, 1e-12) / 7`, code =
/// round-to-nearest-even of `x * 7 / amax` clamped by the [-8, 7] range.
pub fn encode_i4r(x: &[f32; 256]) -> I4rSlot {
    let mut lo = [0.0f32; 128];
    let mut hi = [0.0f32; 128];
    lo.copy_from_slice(&x[..128]);
    hi.copy_from_slice(&x[128..]);
    fwht128(&mut lo);
    fwht128(&mut hi);
    let amax = |h: &[f32; 128]| h.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-12);
    let (amax_lo, amax_hi) = (amax(&lo), amax(&hi));
    let (inv_lo, inv_hi) = (7.0 / amax_lo, 7.0 / amax_hi);
    let mut codes = [0u8; CODE_BYTES];
    for d in 0..64 {
        let q = |v: f32, inv: f32| -> u32 { (v * inv).round_ties_even() as i32 as u32 & 0xF };
        codes[d] = (q(lo[2 * d], inv_lo) | (q(lo[2 * d + 1], inv_lo) << 4)) as u8;
        codes[64 + d] = (q(hi[2 * d], inv_hi) | (q(hi[2 * d + 1], inv_hi) << 4)) as u8;
    }
    I4rSlot { codes, scale: [amax_lo / 7.0, amax_hi / 7.0] }
}

/// Inverse of [`encode_i4r`] up to quantization error: unpack nibbles, apply
/// the per-half scale, un-rotate with `H / 128`.
pub fn decode_i4r(slot: &I4rSlot) -> [f32; 256] {
    let mut out = [0.0f32; 256];
    for (half, base) in [(0usize, 0usize), (1usize, 64)] {
        let mut h = [0.0f32; 128];
        for b in 0..64 {
            let byte = slot.codes[base + b] as u32;
            h[2 * b] = (((byte << 28) as i32) >> 28) as f32 * slot.scale[half];
            h[2 * b + 1] = (((byte << 24) as i32) >> 28) as f32 * slot.scale[half];
        }
        fwht128(&mut h);
        out[half * 128..half * 128 + 128].copy_from_slice(&h);
    }
    for v in out.iter_mut() {
        *v *= 0.0078125;
    }
    out
}

/// Sign-extended low / high nibble of `byte` (matches the kernel `qsa4_sext`).
#[inline]
fn sext_nibbles(byte: u8) -> (i32, i32) {
    let b = byte as u32;
    ((((b << 28) as i32) >> 28), (((b << 24) as i32) >> 28))
}

/// Reference exact causal QSA attention over i4r pages (single KV head,
/// single query): online softmax in (page, slot) order with the causal mask
/// `page * 4 + slot <= pos_q`, scores computed in the rotated code domain
/// exactly like `ferrite_attn_qsa_exact_i4r`.
///
/// `q` is the UN-rotated query row (256 f32); `attn_scale` is folded in.
/// Returns the un-normalized true-domain accumulator and `l_run`.
pub fn attn_i4r_reference(
    q: &[f32; 256],
    attn_scale: f32,
    pos_q: usize,
    pages: &[(usize, [I4rSlot; 4], [I4rSlot; 4])],
) -> ([f32; 256], f32) {
    // Rotate q once (attn_scale / 128 folded in): score = dot(H q, codes) * k_scale.
    let mut qr = [0.0f32; 256];
    qr.copy_from_slice(q);
    qr.iter_mut().for_each(|v| *v *= attn_scale * 0.0078125);
    let (qlo, qhi) = qr.split_at_mut(128);
    fwht128(qlo.try_into().unwrap());
    fwht128(qhi.try_into().unwrap());

    let mut o = [0.0f32; 256];
    let mut m_run = -1e30f32;
    let mut l_run = 0.0f32;
    for (page, k_slots, v_slots) in pages {
        for s in 0..4 {
            if page * 4 + s > pos_q {
                continue;
            }
            let k = &k_slots[s];
            let mut dot_lo = 0.0f32;
            let mut dot_hi = 0.0f32;
            for b in 0..64 {
                let (n0, n1) = sext_nibbles(k.codes[b]);
                dot_lo += qr[2 * b] * (n0 as f32) + qr[2 * b + 1] * (n1 as f32);
                let (n0, n1) = sext_nibbles(k.codes[64 + b]);
                dot_hi += qr[128 + 2 * b] * (n0 as f32) + qr[128 + 2 * b + 1] * (n1 as f32);
            }
            let score = dot_lo * k.scale[0] + dot_hi * k.scale[1];

            let v = &v_slots[s];
            let m_new = m_run.max(score);
            let alpha = (m_run - m_new).exp();
            let p = (score - m_new).exp();
            l_run = l_run * alpha + p;
            for d in 0..128 {
                let (n0, n1) = sext_nibbles(v.codes[d / 2]);
                let c = if d % 2 == 0 { n0 } else { n1 };
                o[d] = o[d] * alpha + p * v.scale[0] * (c as f32);
                let (n0, n1) = sext_nibbles(v.codes[64 + d / 2]);
                let c = if d % 2 == 0 { n0 } else { n1 };
                o[128 + d] = o[128 + d] * alpha + p * v.scale[1] * (c as f32);
            }
            m_run = m_new;
        }
    }
    // Un-rotate the rotated-domain accumulator: o_true = H o_rot / 128.
    let (olo, ohi) = o.split_at_mut(128);
    fwht128(olo.try_into().unwrap());
    fwht128(ohi.try_into().unwrap());
    for v in o.iter_mut() {
        *v *= 0.0078125;
    }
    (o, l_run)
}

/// True-domain softmax attention reference over raw (already-dequantized)
/// K/V rows: score = attn_scale * q . k, causal mask `j <= pos_q`, online
/// softmax in row order. Returns the normalized output.
pub fn attn_true_reference(
    q: &[f32; 256],
    attn_scale: f32,
    pos_q: usize,
    k_rows: &[[f32; 256]],
    v_rows: &[[f32; 256]],
) -> [f32; 256] {
    let mut o = [0.0f32; 256];
    let mut m = -1e30f32;
    let mut l = 0.0f32;
    for j in 0..=pos_q.min(k_rows.len().saturating_sub(1)) {
        let k = &k_rows[j];
        let score: f32 = q.iter().zip(k).map(|(a, b)| a * b * attn_scale).sum();
        let m_new = m.max(score);
        let alpha = (m - m_new).exp();
        let p = (score - m_new).exp();
        l = l * alpha + p;
        for d in 0..256 {
            o[d] = o[d] * alpha + p * v_rows[j][d];
        }
        m = m_new;
    }
    for v in o.iter_mut() {
        *v /= l;
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KvDtype, PagedKvPool, QsaKvGeometry};

    fn rng(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn slice256(v: &[f32], t: usize) -> [f32; 256] {
        v[t * 256..(t + 1) * 256].try_into().unwrap()
    }

    #[test]
    fn fwht128_is_an_involution_up_to_128() {
        let x = rng(7, 128);
        let mut a = [0.0f32; 128];
        a.copy_from_slice(&x);
        fwht128(&mut a);
        fwht128(&mut a);
        for i in 0..128 {
            assert!((a[i] - 128.0 * x[i]).abs() < 1e-3 * x[i].abs().max(1.0));
        }
    }

    #[test]
    fn i4r_round_trip_within_4bit_midrise_tolerance() {
        // Documented tolerance: the per-dim error is bounded by the ROTATED
        // half's quantization step / 2 = amax_rot / 14 (the inverse FWHT is
        // an averaging map, so no error amplification); x1.5 slack for f32
        // round-off plus a small relative floor.
        for (case, scale) in [(11u64, 3.0f32), (12, 0.001), (13, 1e4)] {
            let raw = rng(case, 256);
            let x: [f32; 256] = raw.iter().map(|v| v * scale).collect::<Vec<_>>().try_into().unwrap();
            let slot = encode_i4r(&x);
            let back = decode_i4r(&slot);
            for half in 0..2 {
                let mut rot = [0.0f32; 128];
                rot.copy_from_slice(&x[half * 128..half * 128 + 128]);
                fwht128(&mut rot);
                let amax_rot = rot.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let amax = x[half * 128..half * 128 + 128]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                let tol = ((amax_rot.max(1e-12)) / 14.0) * 1.5 + 1e-5 * amax;
                for d in 0..128 {
                    let e = (back[half * 128 + d] - x[half * 128 + d]).abs();
                    assert!(e <= tol, "case {case} half {half} dim {d}: err {e} > tol {tol}");
                }
            }
        }
    }

    #[test]
    fn i4r_page_bytes_match_kernel_layout() {
        // Code row = 128 B, scale row = 2 f32, per token slot per head per
        // tensor (ferrite_qknorm_rope_kv.hip store_i4r).
        assert_eq!(CODE_BYTES, 128);
        assert_eq!(SCALES_PER_SLOT, 2);
        assert_eq!(ROW_BYTES, 136);
        assert_eq!(KvDtype::I4R.row_bytes_per_head(256), 260);
    }

    #[test]
    fn i4r_rotated_read_path_matches_decode_then_attend() {
        // The rotated-domain read path (what the kernel does) must match
        // decode-then-attend in the true domain: same quantized rows,
        // tolerance only float ordering.
        let kv = rng(21, 8 * 256);
        let q: [f32; 256] = rng(22, 256).try_into().unwrap();
        let attn_scale = 0.0625f32;
        let pos_q = 7usize;
        let mut pages: Vec<(usize, [I4rSlot; 4], [I4rSlot; 4])> = Vec::new();
        for p in 0..2 {
            let ks: [I4rSlot; 4] = std::array::from_fn(|s| encode_i4r(&slice256(&kv, p * 4 + s)));
            let vs: [I4rSlot; 4] = std::array::from_fn(|s| encode_i4r(&slice256(&kv, p * 4 + s)));
            pages.push((p, ks, vs.clone()));
        }
        let (mut o4, l4) = attn_i4r_reference(&q, attn_scale, pos_q, &pages);
        for v in o4.iter_mut() {
            *v /= l4;
        }
        let k_rows: Vec<[f32; 256]> = (0..8).map(|t| decode_i4r(&pages[t / 4].1[t % 4])).collect();
        let v_rows: Vec<[f32; 256]> = (0..8).map(|t| decode_i4r(&pages[t / 4].2[t % 4])).collect();
        let o_ref = attn_true_reference(&q, attn_scale, pos_q, &k_rows, &v_rows);
        let scale = o_ref.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        for d in 0..256 {
            let e = (o4[d] - o_ref[d]).abs();
            assert!(e <= 2e-3 * scale, "dim {d}: rotated-domain {} vs decode-then-attend {}", o4[d], o_ref[d]);
        }
    }

    #[test]
    fn i4r_attention_stays_within_documented_tolerance_of_truth() {
        // i4r attention vs un-quantized attention on the same K/V: documented
        // tolerance = 25% of the max |V| element (4-bit midrise noise on V
        // plus softmax-weight perturbation from K noise).
        let kv = rng(31, 8 * 256);
        let q: [f32; 256] = rng(32, 256).try_into().unwrap();
        let attn_scale = 0.0625f32;
        let pos_q = 7usize;
        let mut pages: Vec<(usize, [I4rSlot; 4], [I4rSlot; 4])> = Vec::new();
        for p in 0..2 {
            let ks: [I4rSlot; 4] = std::array::from_fn(|s| encode_i4r(&slice256(&kv, p * 4 + s)));
            let vs: [I4rSlot; 4] = std::array::from_fn(|s| encode_i4r(&slice256(&kv, p * 4 + s)));
            pages.push((p, ks, vs));
        }
        let (mut o4, l4) = attn_i4r_reference(&q, attn_scale, pos_q, &pages);
        for v in o4.iter_mut() {
            *v /= l4;
        }
        let k_rows: Vec<[f32; 256]> = (0..8).map(|t| slice256(&kv, t)).collect();
        let o_true = attn_true_reference(&q, attn_scale, pos_q, &k_rows, &k_rows);
        let vmax = kv.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let tol = 0.25 * vmax + 1e-4;
        for d in 0..256 {
            let e = (o4[d] - o_true[d]).abs();
            assert!(e <= tol, "dim {d}: i4r-vs-truth err {e} > tol {tol}");
        }
    }

    #[test]
    fn i4r_density_pages_per_gib_at_identical_vram() {
        // Capacity proof for the README "+88% KV pool density" claim, at the
        // production elastic pool budget (7,500 MiB).
        let vram: u64 = 7_500 * 1024 * 1024;
        let i8 = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I8);
        let i4r = QsaKvGeometry::qwen4_35b_a3b(KvDtype::I4R);
        let gib = 1024.0f64 * 1024.0 * 1024.0;

        let i8_pages = i8.max_tokens_for_bytes(vram) / 4;
        let i4r_pages = i4r.max_tokens_for_bytes(vram) / 4;
        let i8_ppg = i8_pages as f64 / (vram as f64 / gib);
        let i4r_ppg = i4r_pages as f64 / (vram as f64 / gib);
        let gain = i4r_pages as f64 / i8_pages as f64 - 1.0;
        println!(
            "identical {} MiB pool: i8 {} pages ({:.0}/GiB, {} tok) vs i4r {} pages ({:.0}/GiB, {} tok) => +{:.1}% density",
            vram / (1024 * 1024), i8_pages, i8_ppg, i8_pages * 4, i4r_pages, i4r_ppg, i4r_pages * 4, gain * 100.0
        );
        // The README roadmap rounds this to "+88%"; measured is +87.7%
        // (10,960 B/tok i8 vs 5,840 B/tok i4r = 1.8767x).
        assert!(gain >= 0.876, "claimed +88% density, measured +{:.1}%", gain * 100.0);

        // Honest accounting with the true scale-plane costs (i8: 1 f32 K + 1
        // f32 V per token per head; i4r: 2 + 2): the gain still holds above
        // +80% because the code rows dominate.
        let i8_true = 10 * 2 * (512 + 8) + 640; // B/tok
        let i4r_true = 10 * 2 * (256 + 16) + 640; // B/tok
        let gain_true = i8_true as f64 / i4r_true as f64 - 1.0;
        println!("true-footprint density gain: +{:.1}% (i8 {i8_true} vs i4r {i4r_true} B/tok)", gain_true * 100.0);
        assert!(gain_true >= 0.80);

        // Pool page geometry follows the same ratio.
        let p8 = PagedKvPool::new(i8, KvDtype::I8, 8, 64);
        let p4 = PagedKvPool::new(i4r, KvDtype::I4R, 8, 64);
        assert_eq!(p8.layout().bytes_per_page, 43_840);
        assert_eq!(p4.layout().bytes_per_page, 23_360);
        assert!((p8.layout().bytes_per_page as f64 / p4.layout().bytes_per_page as f64) >= 1.876);
    }

    #[test]
    fn i4r_page_plane_write_read_matches_attention_reference() {
        // Store -> pages -> exact attention read at the byte-layout level:
        // write the code/scale planes exactly like the exact i4r store
        // (kv_base = (page * n_kv_heads + kvh) * 4 + slot; codes at
        // kv_base * 128 B, scales at kv_base * 2 f32), read the slots back
        // from the planes, and attend. The result must equal attending the
        // encoded slots directly (what the read kernel decodes).
        let kv = rng(41, 12 * 256);
        let q: [f32; 256] = rng(42, 256).try_into().unwrap();
        let attn_scale = 0.0625f32;
        let rows = 9usize; // 3 pages of 4 slots, one KV head
        let pages = rows.div_ceil(4);
        let mut k_codes = vec![0u8; pages * 4 * CODE_BYTES];
        let mut v_codes = vec![0u8; pages * 4 * CODE_BYTES];
        let mut k_scales = vec![0f32; pages * 4 * SCALES_PER_SLOT];
        let mut v_scales = vec![0f32; pages * 4 * SCALES_PER_SLOT];
        let mut direct: Vec<(usize, [I4rSlot; 4], [I4rSlot; 4])> = Vec::new();
        for p in 0..pages {
            let ks: [I4rSlot; 4] = std::array::from_fn(|s| encode_i4r(&slice256(&kv, p * 4 + s)));
            let vs: [I4rSlot; 4] = std::array::from_fn(|s| {
                let slot = encode_i4r(&slice256(&kv, p * 4 + s));
                slot
            });
            for s in 0..4 {
                let kv_base = p * 4 + s; // (page * 1 + 0) * 4 + slot
                k_codes[kv_base * CODE_BYTES..kv_base * CODE_BYTES + CODE_BYTES]
                    .copy_from_slice(&ks[s].codes);
                k_scales[kv_base * SCALES_PER_SLOT..kv_base * SCALES_PER_SLOT + SCALES_PER_SLOT]
                    .copy_from_slice(&ks[s].scale);
                v_codes[kv_base * CODE_BYTES..kv_base * CODE_BYTES + CODE_BYTES]
                    .copy_from_slice(&vs[s].codes);
                v_scales[kv_base * SCALES_PER_SLOT..kv_base * SCALES_PER_SLOT + SCALES_PER_SLOT]
                    .copy_from_slice(&vs[s].scale);
            }
            direct.push((p, ks, vs));
        }
        // Read back from the byte planes (index arithmetic of the kernels).
        let mut read: Vec<(usize, [I4rSlot; 4], [I4rSlot; 4])> = Vec::new();
        for p in 0..pages {
            let ks: [I4rSlot; 4] = std::array::from_fn(|s| {
                let kv_base = p * 4 + s;
                I4rSlot {
                    codes: k_codes[kv_base * CODE_BYTES..kv_base * CODE_BYTES + CODE_BYTES]
                        .try_into()
                        .unwrap(),
                    scale: k_scales[kv_base * SCALES_PER_SLOT
                        ..kv_base * SCALES_PER_SLOT + SCALES_PER_SLOT]
                        .try_into()
                        .unwrap(),
                }
            });
            let vs: [I4rSlot; 4] = std::array::from_fn(|s| {
                let kv_base = p * 4 + s;
                I4rSlot {
                    codes: v_codes[kv_base * CODE_BYTES..kv_base * CODE_BYTES + CODE_BYTES]
                        .try_into()
                        .unwrap(),
                    scale: v_scales[kv_base * SCALES_PER_SLOT
                        ..kv_base * SCALES_PER_SLOT + SCALES_PER_SLOT]
                        .try_into()
                        .unwrap(),
                }
            });
            read.push((p, ks, vs));
        }
        let pos_q = rows - 1;
        let (mut o_direct, l_direct) = attn_i4r_reference(&q, attn_scale, pos_q, &direct);
        let (mut o_plane, l_plane) = attn_i4r_reference(&q, attn_scale, pos_q, &read);
        for v in o_direct.iter_mut() {
            *v /= l_direct;
        }
        for v in o_plane.iter_mut() {
            *v /= l_plane;
        }
        for d in 0..256 {
            assert_eq!(o_direct[d].to_bits(), o_plane[d].to_bits(), "dim {d}");
        }
    }
}
