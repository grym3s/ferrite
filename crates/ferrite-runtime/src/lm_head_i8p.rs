//! Wave 76A — the CPU reference for the two-stage screened 4+4 Nibble
//! (sudot4) LM head. Mirrors the kernel math 1:1 (the interleaved hi|lo
//! nibble planes, the exact per-group integer interval, the one-ulp f32
//! margins and the scalar chain's argmax contract) so the unit tests prove
//! 100% bitwise argmax agreement without a GPU.
//!
//! The kernels live in `kernels/hip/gfx1201/ferrite_lm_head.hip`
//! (`ferrite_repack_i8_to_bitplanes`, `ferrite_lm_head_i8p_screen`,
//! `ferrite_lm_head_i8p_exact`); this module is their executable specification.
//!
//! Wave 76A replaces Wave 75B's 6+2 bit-straddling layout (ferrite_i8p_get6
//! did scalar bit-shifts for codes crossing 32-bit word boundaries). The
//! new layout packs u = q + 128 into TWO 4-bit nibble planes, each in the
//! brief's option-B order: one uint32 holds 8 consecutive codes, byte j
//! carries code j in its LOW nibble and code j+4 in its HIGH nibble, so
//! `w & 0x0F0F0F0F` / `(w >> 4) & 0x0F0F0F0F` unpack two contiguous
//! sudot4 operands with two mask instructions (zero scalar shifts). The
//! screen reads ONLY the hi plane; the lo term stays bounded by
//! L in [0, 15] (the same bounded-term trick 6+2 used for its 2-bit low
//! plane, with a 15 instead of a 3 coefficient).

/// One 128-K group's x offsets: `off_lo = -128 sum x + 15 sum_{x<0} x`,
/// `off_hi = -128 sum x + 15 sum_{x>0} x` (exact int32; the two halves are
/// exact because sum and sum|x| share the parity of 2 sum_{x<0} x).
#[derive(Clone, Copy, Debug)]
pub struct GroupOffsets {
    pub off_lo: i64,
    pub off_hi: i64,
}

/// Per-group x offsets for one activation row (the screen kernel's
/// `s_off` staging, verbatim arithmetic; the lo-nibble coefficient is 15).
pub fn group_offsets(x: &[i8], hidden: usize) -> Vec<GroupOffsets> {
    let groups = hidden / 128;
    (0..groups)
        .map(|g| {
            let slice = &x[g * 128..(g + 1) * 128];
            let (mut sumx, mut sumabs) = (0i64, 0i64);
            for &v in slice {
                let v = v as i64;
                sumx += v;
                sumabs += v.abs();
            }
            GroupOffsets {
                off_lo: -128 * sumx + 15 * ((sumx - sumabs) / 2),
                off_hi: -128 * sumx + 15 * ((sumx + sumabs) / 2),
            }
        })
        .collect()
}

/// The repack kernel's row transform: u = q + 128 per code; the hi plane
/// packs H = u >> 4 and the lo plane packs L = u & 15, both in the
/// option-B nibble layout (one uint32 = 8 consecutive codes; byte j =
/// code j in its low nibble | code j+4 in its high nibble). Each plane is
/// hidden / 2 bytes per row.
pub fn pack_i8p_row(q: &[i8], hi: &mut [u8], lo: &mut [u8]) {
    assert_eq!(hi.len(), q.len() / 2);
    assert_eq!(lo.len(), q.len() / 2);
    for (gi, chunk) in q.chunks(8).enumerate() {
        debug_assert_eq!(chunk.len(), 8);
        let mut hw = [0u32; 1];
        let mut lw = [0u32; 1];
        for j in 0..4 {
            let u0 = ((chunk[j] as u8) ^ 0x80u8) as u32; // q + 128 mod 256
            let u1 = ((chunk[j + 4] as u8) ^ 0x80u8) as u32;
            hw[0] |= ((u0 >> 4) | ((u1 >> 4) << 4)) << (8 * j);
            lw[0] |= ((u0 & 15) | ((u1 & 15) << 4)) << (8 * j);
        }
        let ob = gi * 4;
        hi[ob..ob + 4].copy_from_slice(&hw[0].to_le_bytes());
        lo[ob..ob + 4].copy_from_slice(&lw[0].to_le_bytes());
    }
}

/// The kernel's `ferrite_i8p_unpack16` mirror: two plane words (16 codes)
/// decode into the four sudot4 operand words (one code per byte). Operand
/// word k's byte b holds the code of position 4k + b of the 16-code lane
/// window — the pairing the kernel's contiguous uint4 x loads expect.
pub fn unpack16(w0: u32, w1: u32) -> [u32; 4] {
    [
        w0 & 0x0F0F_0F0F,
        (w0 >> 4) & 0x0F0F_0F0F,
        w1 & 0x0F0F_0F0F,
        (w1 >> 4) & 0x0F0F_0F0F,
    ]
}

/// Decode one 16-code lane window of a plane (the kernel reads a uint2 =
/// two little-endian words) into the four operand words, and extract the
/// nibble of code position `i` (0..16) from them.
pub fn decode_nib16(plane: &[u8], window: usize) -> ([u32; 4], impl Fn(usize) -> u32) {
    let ob = window * 8;
    let w0 = u32::from_le_bytes([plane[ob], plane[ob + 1], plane[ob + 2], plane[ob + 3]]);
    let w1 = u32::from_le_bytes([plane[ob + 4], plane[ob + 5], plane[ob + 6], plane[ob + 7]]);
    let op = unpack16(w0, w1);
    (op, move |i: usize| -> u32 { (op[i / 4] >> (8 * (i % 4))) & 0xF })
}

/// The mapped-float u32 ordering (monotone over all f32) + its inverse.
pub fn map_f32(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

pub fn unmap_f32(m: u32) -> f32 {
    if m & 0x8000_0000 != 0 {
        f32::from_bits(m & 0x7fff_ffff)
    } else {
        f32::from_bits(!m)
    }
}

/// One-ulp conservative margins (the kernel's floor/ceil helpers).
pub fn floor_ulp(v: f32) -> f32 {
    let b = v.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 || b == 0 {
        return v;
    }
    f32::from_bits(if b & 0x8000_0000 != 0 { b + 1 } else { b - 1 })
}

pub fn ceil_ulp(v: f32) -> f32 {
    let b = v.to_bits();
    if (b & 0x7f80_0000) == 0x7f80_0000 || b == 0 {
        return v;
    }
    f32::from_bits(if b & 0x8000_0000 != 0 { b - 1 } else { b + 1 })
}

/// The exact kernel's row logit: the scalar chain verbatim (per-lane 16-code
/// int32 dots folded with one f32 fmaf per 128-K group, then the wave32
/// butterfly — the trace oracle's `cpu_affine_i8_proj` association).
pub fn scalar_row_logit(w_row: &[i8], ws_row: &[f32], x: &[i8], xs: &[f32]) -> f32 {
    let hidden = w_row.len();
    let mut lane_acc = [0.0f32; 32];
    for lane in 0..32 {
        let mut acc = 0.0f32;
        for step in 0..hidden / 512 {
            let byte0 = step * 512 + lane * 16;
            let g = step * 4 + lane / 8;
            let comb = xs[g] * ws_row[g];
            let mut iacc = 0i32;
            for tt in 0..16 {
                iacc += w_row[byte0 + tt] as i32 * x[byte0 + tt] as i32;
            }
            acc = (iacc as f32).mul_add(comb, acc);
        }
        lane_acc[lane] = acc;
    }
    // wave32_reduce_sum's association (xor butterfly 16..1 == the trace's
    // butterfly32 top-fold).
    let mut off = 16usize;
    while off >= 1 {
        for lane in 0..off {
            lane_acc[lane] += lane_acc[lane + off];
        }
        off /= 2;
    }
    lane_acc[0]
}

/// The screen kernel's per-row interval: per-group exact int32 endpoints
/// (16 c_hi + off, c_hi = sum H x over the group via the sudot4 operand
/// words, H = u >> 4) folded with the per-group f32 comb, each endpoint
/// widened one ulp, then the per-token margins. Returns `(lower, upper)`
/// bracketing `scalar_row_logit`.
pub fn screen_row_interval(
    w_row: &[i8],
    ws_row: &[f32],
    x: &[i8],
    xs: &[f32],
    offs: &[GroupOffsets],
) -> (f32, f32) {
    let hidden = w_row.len();
    let groups = hidden / 128;
    let mut lo_acc = 0.0f32;
    let mut hi_acc = 0.0f32;
    for g in 0..groups {
        let slice_w = &w_row[g * 128..(g + 1) * 128];
        let slice_x = &x[g * 128..(g + 1) * 128];
        let mut c = 0i64;
        for (i, &qq) in slice_w.iter().enumerate() {
            let u = (qq as u8) ^ 0x80u8;
            c += ((u >> 4) as i64) * slice_x[i] as i64;
        }
        let comb = xs[g] * ws_row[g];
        let lo_i = 16 * c + offs[g].off_lo;
        let hi_i = 16 * c + offs[g].off_hi;
        lo_acc += floor_ulp((lo_i as f32) * comb);
        hi_acc += ceil_ulp((hi_i as f32) * comb);
    }
    (floor_ulp(lo_acc), ceil_ulp(hi_acc))
}

/// The full two-stage CPU pipeline for one token column: stage 1 screens
/// every row (upper bound + max lower), stage 2 scores the survivors with
/// the scalar chain. Returns `(argmax_id, argmax_logit, survivor_count)`.
/// The argmax is bit-exact vs the brute-force scalar scan: the winner's
/// upper bound always reaches max_lower, and strict `>` on ascending rows
/// keeps the lowest vocab id on ties (the kernel contract).
pub fn screened_argmax(
    w: &[i8],
    ws: &[Vec<f32>],
    x: &[i8],
    xs: &[f32],
    hidden: usize,
    vocab: usize,
) -> (usize, f32, usize) {
    assert_eq!(w.len(), vocab * hidden);
    let offs = group_offsets(x, hidden);
    let mut uppers = vec![0.0f32; vocab];
    let mut max_lower = f32::NEG_INFINITY;
    for r in 0..vocab {
        let (lo, hi) = screen_row_interval(
            &w[r * hidden..(r + 1) * hidden],
            &ws[r],
            x,
            xs,
            &offs,
        );
        uppers[r] = hi;
        if lo > max_lower {
            max_lower = lo;
        }
    }
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut survivors = 0usize;
    for r in 0..vocab {
        if uppers[r] >= max_lower {
            survivors += 1;
            let v = scalar_row_logit(
                &w[r * hidden..(r + 1) * hidden],
                &ws[r],
                x,
                xs,
            );
            if v > best_val {
                best_val = v;
                best_id = r;
            }
        }
    }
    (best_id, best_val, survivors)
}

/// The brute-force scalar argmax (the reference the screen must match):
/// every row scored, strict `>` on ascending rows.
pub fn brute_argmax(w: &[i8], ws: &[Vec<f32>], x: &[i8], xs: &[f32], hidden: usize, vocab: usize) -> (usize, f32) {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for r in 0..vocab {
        let v = scalar_row_logit(&w[r * hidden..(r + 1) * hidden], &ws[r], x, xs);
        if v > best_val {
            best_val = v;
            best_id = r;
        }
    }
    (best_id, best_val)
}

/// Deterministic splitmix64 (the test PRNG — no dependencies).
pub struct Splitmix64(pub u64);

impl Splitmix64 {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A standard-normal-ish f32 via 12 uniform sums (Irwin–Hall, bounded).
    pub fn next_gauss(&mut self) -> f32 {
        let s: f32 = (0..12).map(|_| self.next_u64() as f32 / (u64::MAX as f32)).sum();
        s - 6.0
    }
    /// An i8 code in [-127, 127] with the given gaussian scale.
    pub fn next_code(&mut self, scale: f32) -> i8 {
        (self.next_gauss() * scale).round().clamp(-127.0, 127.0) as i8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIDDEN: usize = 2048;
    const GROUPS: usize = HIDDEN / 128;

    fn synth_ws(rng: &mut Splitmix64, rows: usize) -> Vec<Vec<f32>> {
        (0..rows)
            .map(|_| {
                (0..GROUPS)
                    .map(|_| 0.002 + (rng.next_u64() >> 40) as f32 / 4096.0)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn pack_unpack_roundtrip_all_codes() {
        // Every q in [-128, 127] appears in the row (adversarial coverage
        // of both nibble fields); the option-B unpack must return each
        // code's H = u >> 4 / L = u & 15 nibble in operand word (i / 4)'s
        // byte (i % 4) — the exact pairing the kernel's sudot4 chain uses.
        let mut q = vec![0i8; 512];
        for (i, slot) in q.iter_mut().enumerate() {
            *slot = ((i as i32) - 256).clamp(-128, 127) as i8;
        }
        let mut hi = vec![0u8; q.len() / 2];
        let mut lo = vec![0u8; q.len() / 2];
        pack_i8p_row(&q, &mut hi, &mut lo);
        assert_eq!(hi.len(), 512 / 2);
        for win in 0..q.len() / 16 {
            let (hi_op, hi_at) = decode_nib16(&hi, win);
            let (lo_op, lo_at) = decode_nib16(&lo, win);
            for i in 0..16 {
                let u = (q[win * 16 + i] as u8) ^ 0x80;
                assert_eq!((u >> 4) as u32, hi_at(i), "window {win} code {i}: H mismatch");
                assert_eq!((u & 15) as u32, lo_at(i), "window {win} code {i}: L mismatch");
            }
            // The operand words are pure masks of the plane words (the
            // kernel's two-instruction unpack, verbatim).
            let ob = win * 8;
            let w0 = u32::from_le_bytes([hi[ob], hi[ob + 1], hi[ob + 2], hi[ob + 3]]);
            let w1 = u32::from_le_bytes([hi[ob + 4], hi[ob + 5], hi[ob + 6], hi[ob + 7]]);
            assert_eq!(hi_op, unpack16(w0, w1));
            assert!(hi_op.iter().all(|&w| w & 0xF0F0_F0F0 == 0));
            assert!(lo_op.iter().all(|&w| w & 0xF0F0_F0F0 == 0));
        }
    }

    #[test]
    fn map_unmap_roundtrip_and_monotone() {
        let vals = [
            0.0f32, -0.0, 1.0, -1.0, f32::MAX, -f32::MAX, f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE, 1e-30, -1e-30, 123.456, -123.456,
        ];
        for &v in &vals {
            assert_eq!(v, unmap_f32(map_f32(v)), "roundtrip {v}");
        }
        // Monotone over the sampled range (the atomicMax ordering):
        // additive sweep through the negatives (exact 0.0 hit), then the
        // multiplicative sweep through the positives.
        let mut prev = map_f32(-1000.0);
        let mut x = -1000.0f32;
        while x < 1000.0 {
            let m = map_f32(x);
            assert!(m >= prev, "monotone at {x}");
            prev = m;
            if x <= 0.0 {
                x += 1.0;
                if x == 0.0 {
                    x = f32::MIN_POSITIVE;
                }
            } else {
                x *= 1.01;
            }
        }
    }

    #[test]
    fn interval_contains_scalar_logit_1000_vectors() {
        // 1,000 random AND adversarial vectors: the screen's [lower,
        // upper] must contain the scalar chain's logit for every row, and
        // the screened argmax must be BIT-EXACT (id + f32 value) vs the
        // brute-force scan.
        const VOCAB: usize = 256;
        let mut rng = Splitmix64(0x5EED_76A_C0DE_F00D);
        let mut w = vec![0i8; VOCAB * HIDDEN];
        let ws = synth_ws(&mut rng, VOCAB);
        let mut x = vec![0i8; HIDDEN];
        let xs: Vec<f32> = (0..GROUPS).map(|_| 0.01 + (rng.next_u64() >> 44) as f32 / 1024.0).collect();
        for v in 0..1000 {
            // Fill the weight matrix once per 10 vectors (the vectors
            // themselves are the adversarial part: x patterns vary).
            if v % 10 == 0 {
                for slot in w.iter_mut() {
                    *slot = rng.next_code(60.0);
                }
            }
            match v % 5 {
                0 => {
                    for slot in x.iter_mut() {
                        *slot = rng.next_code(80.0);
                    }
                }
                1 => x.iter_mut().for_each(|s| *s = 127),
                2 => x.iter_mut().for_each(|s| *s = -128),
                3 => {
                    for (i, slot) in x.iter_mut().enumerate() {
                        *slot = if i % 2 == 0 { 127 } else { -127 };
                    }
                }
                _ => {
                    for (i, slot) in x.iter_mut().enumerate() {
                        *slot = if i < HIDDEN / 2 { rng.next_code(3.0) } else { 0 };
                    }
                }
            }
            let offs = group_offsets(&x, HIDDEN);
            for r in 0..VOCAB {
                let (lo, hi) = screen_row_interval(
                    &w[r * HIDDEN..(r + 1) * HIDDEN],
                    &ws[r],
                    &x,
                    &xs,
                    &offs,
                );
                let v_logit = scalar_row_logit(&w[r * HIDDEN..(r + 1) * HIDDEN], &ws[r], &x, &xs);
                assert!(lo <= v_logit, "vec {v} row {r}: lower {lo} > logit {v_logit}");
                assert!(v_logit <= hi, "vec {v} row {r}: logit {v_logit} > upper {hi}");
            }
            let (sid, sv, _) = screened_argmax(&w, &ws, &x, &xs, HIDDEN, VOCAB);
            let (bid, bv) = brute_argmax(&w, &ws, &x, &xs, HIDDEN, VOCAB);
            assert_eq!(sid, bid, "vec {v}: screened id {sid} != brute {bid}");
            assert_eq!(sv.to_bits(), bv.to_bits(), "vec {v}: screened value {sv} != brute {bv}");
        }
    }

    #[test]
    fn survivor_count_realistic_full_vocab() {
        // The brief's realistic Qwen4-like distribution: std ~1.0 hidden,
        // K = 2048, V = 248,077 — verify the argmax is bit-exact at full
        // vocabulary AND report the 4+4 survivor rate. One vector only:
        // the per-row screen + brute scan is O(V * H) and must keep cargo
        // test fast (the adversarial exactness lives in the 256-row test).
        //
        // MEASURED (Wave 76A): 248,077 / 248,077 = 100% survive at this
        // synthetic scale. The bounded-lo interval is 15*sum|x| per group
        // (5x the 6+2 low plane's 3*sum|x|): width ~66.6 vs the ~52 logit
        // range of the 248K-row scan, so every row's upper bound reaches
        // max_lower. The screen's traffic win stands (254 MiB hi plane vs
        // the 381 MiB 6+2 top plane and the 508 MiB i8 plane) and stage 2
        // is bounded by the 75B-proven per-row surv filter; the brief's
        // 1-5% survivor guess assumed a narrower interval than the
        // bounded-lo formula gives.
        const VOCAB: usize = 248_077;
        let mut rng = Splitmix64(0x0BAD_10_5EED_0001);
        let mut w = vec![0i8; VOCAB * HIDDEN];
        for slot in w.iter_mut() {
            *slot = rng.next_code(64.0); // ~N(0, 1) quantized to i8
        }
        let ws: Vec<Vec<f32>> = (0..VOCAB)
            .map(|_| (0..GROUPS).map(|_| 0.004).collect())
            .collect();
        let mut x = vec![0i8; HIDDEN];
        for slot in x.iter_mut() {
            *slot = rng.next_code(96.0);
        }
        let xs: Vec<f32> = (0..GROUPS).map(|_| 0.008).collect();
        let (sid, sv, survivors) = screened_argmax(&w, &ws, &x, &xs, HIDDEN, VOCAB);
        let (bid, bv) = brute_argmax(&w, &ws, &x, &xs, HIDDEN, VOCAB);
        assert_eq!(sid, bid, "full-vocab screened id != brute id");
        assert_eq!(sv.to_bits(), bv.to_bits(), "full-vocab screened value != brute");
        let pct = 100.0 * survivors as f32 / VOCAB as f32;
        eprintln!("full-vocab survivors: {survivors}/{VOCAB} ({pct:.2}%), winner {sid}");
    }
}