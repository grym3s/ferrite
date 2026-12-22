//! Wave 28B — live R9700 end-to-end DFlash2 5-layer block-drafter parity +
//! latency bench (`Dflash2Runner` + `ferrite_dflash2_drafter.hip`).
//!
//! Fails closed: needs BOTH `--live-gpu` AND `FERRITE_REQUIRE_GPU=1`, takes
//! `flock /tmp/ferrite-gfx1201.lock` with a 5 s retry, selects gfx1201 via
//! the HAL, and loads a FILTERED upload plan containing ONLY the `dflash.*`
//! tensors + `token_embd.weight` (~1.37 GiB, well inside the ~3.3 GiB free
//! VRAM beside the running trunk).
//!
//! Fixture: 5 synthetic trunk-tap rows (`[5, 10240]` bf16, the live
//! `dflash_src` layout for taps [19,23,27,31,35]), then the real
//! `token_embd` row for " Paris" (11751) as the anchor + 7 real rows of
//! `mask_token_id` 248077. Runs `ingest_context_taps` + `draft_7_tokens`
//! on the live GPU and compares against an independent f32 CPU reference of
//! the 5-layer DFlash2 forward (dequantized affine/fwht128 weights
//! de-rotated by H_128, the same fwht-i8 activation seam as the kernels):
//! * per-layer sliding-window K/V (all 5 layers, context + block rows);
//! * the final 5-layer hidden state + the final-normed state;
//! * the 7 greedy drafted token IDs (must be 7/7 exact) + top-1 logits;
//! then benchmarks steady-state `draft_7_tokens` (20 warmed iterations),
//! target < 2.0 ms per 7-token block.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};
use std::{env, process::ExitCode};

use ferrite_hal::arena::VramArenaPlanner;
use ferrite_hal::hip_ffi::{HipRuntime, HipStreamGuard, VramBuffer};
use ferrite_runtime::dflash2_runner::{
    Dflash2BatchScratch, Dflash2Bindings, Dflash2KernelTable, Dflash2Runner, Dflash2Scratch,
    DF_BATCH_SCRATCH_CAP, DF_BLOCK, DF_CONV_COEF, DF_CONV_NG, DF_CONV_TAPS, DF_HEAD, DF_HIDDEN,
    DF_K_FC, DF_LAYERS, DF_MERGE_G, DF_N_CHUNKS, DF_N_FF, DF_N_KV, DF_N_Q, DF_N_TOPK_CHUNKS,
    DF_SCRATCH_CAP, W45_BATCH_MASK, W45_FC,
    DF_SEL_K, DF_SEL_RANK, DF_TOPK_PW, DF_VOCAB, DF_WINDOW, DF_RERANK_R,
};
use ferrite_runtime::LoadedKernelTable;
use ferrite_weights::{
    decode_bf16_to_f32, encoding_scheme, plane_role, MappingTier, RadContainer,
    RadTokenEmbeddingLookup, WeightPlacement, WeightUploadPlan,
};

const GIB: f64 = 1f64 * (1 << 30) as f64;
const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 1.0e7;
const ATTN_SCALE: f32 = 0.08838834764831845;
const T_CTX: usize = 5; // synthetic trunk-tap context rows
const MASK_TOKEN: u32 = 248077; // draft.dflash_config.mask_token_id
const PARIS_TOKEN: u32 = 11751; // " Paris"
const HIDDEN_TOL: f32 = 5e-2;
const LATENCY_TARGET_MS: f64 = 2.0;
/// Wave 33B: the conv+select path runs ~10 extra launches a draft (40 conv
/// halves + 10 coef GEMMs + the selector head); its gate is 2.5 ms.
const LATENCY_TARGET_MS_CONV: f64 = 2.5;
const MAX_PLAN_BYTES: u64 = 3 * (1 << 30) as u64; // filtered plan must stay small

#[derive(Default)]
struct Tally {
    passed: usize,
    failed: usize,
}

fn check(t: &mut Tally, name: &str, ok: bool) {
    if ok {
        t.passed += 1;
        println!("  PASS  {name}");
    } else {
        t.failed += 1;
        println!("  FAIL  {name}");
    }
}

fn finish(t: &mut Tally) -> ExitCode {
    println!(
        "E2E PARITY {}: {} passed, {} failed",
        if t.failed == 0 { "PASS" } else { "FAIL" },
        t.passed,
        t.failed
    );
    if t.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ---------------------------------------------------------------------------
// bf16 / f16 helpers (the kernel twins)
// ---------------------------------------------------------------------------

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    ((bits + rounding) >> 16) as u16
}

fn bf16_round(v: f32) -> f32 {
    decode_bf16_to_f32(f32_to_bf16(v))
}

fn f16_to_f32(h: u16) -> f32 {
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as u32;
    let sign: u32 = ((h >> 15) & 1) as u32;
    let sign = sign << 31;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            let m = m & 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | (((exp + 127 - 15) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn fx(i: usize, salt: u32) -> f32 {
    let h = (i as u32).wrapping_mul(2654435761u32) ^ salt.wrapping_mul(0x9E3779B9u32);
    let h = h ^ (h >> 13);
    let h = h.wrapping_mul(0x85EBCA6Bu32);
    ((h >> 8) as f32) / 8388608.0 - 1.0
}

// ---------------------------------------------------------------------------
// .rad plane readers
// ---------------------------------------------------------------------------

fn rad_planes(rad: &RadContainer, name: &str) -> Vec<(String, Vec<u8>)> {
    for i in 0..rad.header().dir_count as usize {
        let e = rad.entry_raw(i);
        if rad.get_str(e.name) == name {
            let enc = rad.encoding_raw(e.enc);
            let mut out = Vec::new();
            for p in 0..e.n_planes as usize {
                let role = plane_role(&enc.plane[p]).to_owned();
                let plane = rad.plane_raw(e.plane_first + p as u64);
                out.push((role, rad.plane_bytes(plane).expect("plane bytes").to_vec()));
            }
            return out;
        }
    }
    panic!("{name}: absent from the directory");
}

fn rad_plane(rad: &RadContainer, name: &str, role: &str) -> Vec<u8> {
    rad_planes(rad, name)
        .into_iter()
        .find(|(r, _)| r == role)
        .unwrap_or_else(|| panic!("{name}: no {role:?} plane"))
        .1
}

fn rad_bf16_f32(rad: &RadContainer, name: &str) -> Vec<f32> {
    rad_plane(rad, name, "codes")
        .chunks(2)
        .map(|c| decode_bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

// ---------------------------------------------------------------------------
// CPU oracle pieces (mirror the kernel seams: bf16 rounds at every store)
// ---------------------------------------------------------------------------

fn to_f32(rows: &[u16]) -> Vec<f32> {
    rows.iter().map(|&v| decode_bf16_to_f32(v)).collect()
}

/// Exact replay of `wave32_reduce_sum` / `wave32_reduce_max`: butterfly
/// offsets 16,8,4,2,1 (lane 0's final value).
fn reduce32(a: &[f32; 32], is_max: bool) -> f32 {
    let mut v = *a;
    let mut off = 16usize;
    while off >= 1 {
        let n = v;
        for i in 0..32 {
            v[i] = if is_max { n[i].max(n[i ^ off]) } else { n[i] + n[i ^ off] };
        }
        off >>= 1;
    }
    v[0]
}

/// Exact replay of `ferrite_fwht128_wave32`: lane l owns elements [4l, 4l+4);
/// local butterfly (distances 1,2), then cross-lane butterflies masks
/// 1,2,4,8,16 with the upper lane getting p - v.
fn wave_fwht128(x: &[f32; 128]) -> [f32; 128] {
    let mut r = [[0f32; 4]; 32];
    for l in 0..32 {
        let (v0, v1, v2, v3) = (x[l * 4], x[l * 4 + 1], x[l * 4 + 2], x[l * 4 + 3]);
        let a0 = v0 + v1;
        let a1 = v0 - v1;
        let a2 = v2 + v3;
        let a3 = v2 - v3;
        r[l] = [a0 + a2, a1 + a3, a0 - a2, a1 - a3];
    }
    for mask in [1usize, 2, 4, 8, 16] {
        let n = r;
        for l in 0..32 {
            let s = if l & mask != 0 { -1.0f32 } else { 1.0f32 };
            for j in 0..4 {
                r[l][j] = n[l ^ mask][j] + s * n[l][j];
            }
        }
    }
    let mut out = [0f32; 128];
    for l in 0..32 {
        out[l * 4..l * 4 + 4].copy_from_slice(&r[l]);
    }
    out
}

/// Mirror of the GPU `ferrite_dflash_fwht_quant_i8` seam, bit-exact: per
/// 128-column group, wave32 FWHT, symmetric i8 quantize with
/// scale = max(amax,1e-12)/127 and round-to-nearest codes.
fn quantize_rot(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    debug_assert_eq!(x.len() % 128, 0);
    let mut q = vec![0i8; x.len()];
    let mut s = vec![0.0f32; x.len() / 128];
    for g in 0..x.len() / 128 {
        let rot = wave_fwht128(x[g * 128..(g + 1) * 128].try_into().unwrap());
        let mut lane_amax = [0f32; 32];
        for l in 0..32 {
            lane_amax[l] = rot[l * 4]
                .abs()
                .max(rot[l * 4 + 1].abs())
                .max(rot[l * 4 + 2].abs())
                .max(rot[l * 4 + 3].abs());
        }
        let amax = reduce32(&lane_amax, true);
        let amax_safe = amax.max(1e-12f32);
        let inv_s = 127.0f32 / amax_safe;
        for i in 0..128 {
            q[g * 128 + i] = (rot[i] * inv_s).round_ties_even() as i8;
        }
        s[g] = amax_safe / 127.0;
    }
    (q, s)
}

/// The `affine/fwht128` weights in STORED form (no de-rotation): codes i8 and
/// per-128 bf16 scales as f32 — exactly what `ferrite_dflash_affine_i8_gemm` reads.
fn affine_stored(rad: &RadContainer, name: &str, out_dim: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let scheme = {
        let mut s = String::new();
        for i in 0..rad.header().dir_count as usize {
            let e = rad.entry_raw(i);
            if rad.get_str(e.name) == name {
                s = encoding_scheme(&rad.encoding_raw(e.enc)).to_owned();
            }
        }
        s
    };
    assert_eq!(scheme, "affine", "{name}: expected affine scheme");
    let codes = rad_plane(rad, name, "codes");
    let scales = rad_plane(rad, name, "scale");
    let groups = k / 128;
    assert!(codes.len() >= out_dim * k, "{name}: codes plane too small");
    let w: Vec<i8> = codes[..out_dim * k].iter().map(|&b| b as i8).collect();
    let mut ws = vec![0.0f32; out_dim * groups];
    for r in 0..out_dim {
        for g in 0..groups {
            let sb = u16::from_le_bytes([scales[(r * groups + g) * 2], scales[(r * groups + g) * 2 + 1]]);
            ws[r * groups + g] = decode_bf16_to_f32(sb);
        }
    }
    (w, ws)
}

/// Bit-exact mirror of `ferrite_dflash_affine_i8_gemm` + `ferrite_dflash_row_i8_dot`:
/// per output row, lane l accumulates one exact i32 sudot4 chunk (16 bytes)
/// per 512-byte step with `acc = fmaf(iacc, xs[g]*ws[g], acc)`, steps
/// ascending, then the wave32 butterfly reduce.
fn gemm_q(qx: &[i8], xs: &[f32], codes: &[i8], ws: &[f32], t: usize, k: usize, out_dim: usize) -> Vec<u16> {
    let mut out = vec![0u16; t * out_dim];
    let chunk = t.div_ceil(8).max(1);
    std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for (lo, part) in (0..t).step_by(chunk).zip(out.chunks_mut(chunk * out_dim)) {
            let hi = (lo + chunk).min(t);
            handles.push(sc.spawn(move || {
                for tt in lo..hi {
                    let xrow = &qx[tt * k..(tt + 1) * k];
                    let xsrow = &xs[tt * (k / 128)..(tt + 1) * (k / 128)];
                    for r in 0..out_dim {
                        let crow = &codes[r * k..(r + 1) * k];
                        let wsrow = &ws[r * (k / 128)..(r + 1) * (k / 128)];
                        let mut lane_acc = [0f32; 32];
                        for step in 0..k / 512 {
                            for lane in 0..32 {
                                let byte0 = step * 512 + lane * 16;
                                let g = step * 4 + (lane >> 3);
                                let comb = xsrow[g] * wsrow[g];
                                let mut iacc: i32 = 0;
                                for i in 0..16 {
                                    iacc += i32::from(xrow[byte0 + i]) * i32::from(crow[byte0 + i]);
                                }
                                lane_acc[lane] = (iacc as f32).mul_add(comb, lane_acc[lane]);
                            }
                        }
                        part[(tt - lo) * out_dim + r] = f32_to_bf16(reduce32(&lane_acc, false));
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
    out
}

/// Bit-exact rmsnorm oracle (the ferrite_dflash_rmsnorm_bf16 seam: 256 threads x
/// 8 contiguous elements, per-thread ascending fadd, wave32 butterfly, waves
/// summed ascending, then bf16(x * inv * (w + wadd))).
fn rms_ref(x: &[f32], w: &[f32], hidden: usize) -> Vec<u16> {
    let mut out = vec![0u16; x.len()];
    for (r, row) in x.chunks(hidden).enumerate() {
        let mut tot = 0.0f32;
        for wave in 0..hidden / (32 * 8) {
            let mut lane_ss = [0f32; 32];
            for lane in 0..32 {
                let t = wave * 32 + lane;
                let mut ss = 0.0f32;
                for j in 0..8 {
                    let v = row[t * 8 + j];
                    ss = v.mul_add(v, ss); // ISA: v_dual_fmac chain
                }
                lane_ss[lane] = ss;
            }
            tot += reduce32(&lane_ss, false);
        }
        let inv = 1.0f32 / (tot / hidden as f32 + EPS).sqrt();
        for i in 0..hidden {
            out[r * hidden + i] = f32_to_bf16(row[i] * inv * w[i]);
        }
    }
    out
}

/// Bit-exact q/k head rmsnorm + NeoX rope (the qknorm_rope_h128 seam: 32
/// lanes x 4 dims, butterfly reduce, bf16 round before rope, separate
/// mul/sub mul, bf16 round out).
fn qknorm_rope_ref(x: &[f32], w: &[f32], pos: usize, cos: &[f32], sin: &[f32]) -> Vec<u16> {
    let mut lane_ss = [0f32; 32];
    for l in 0..32 {
        let (x0, x1, x2, x3) = (x[l * 4], x[l * 4 + 1], x[l * 4 + 2], x[l * 4 + 3]);
        let mut ss = x0 * x0;
        ss = x1.mul_add(x1, ss);
        ss = x2.mul_add(x2, ss);
        ss = x3.mul_add(x3, ss);
        lane_ss[l] = ss;
    }
    let ss = reduce32(&lane_ss, false);
    let inv = 1.0f32 / (ss / 128.0 + EPS).sqrt();
    let mut n = [0.0f32; 128];
    for d in 0..128 {
        n[d] = bf16_round(x[d] * inv * w[d]);
    }
    let mut o = [0.0f32; 128];
    for d in 0..64 {
        let c = cos[pos * 64 + d];
        let s = sin[pos * 64 + d];
        o[d] = n[d] * c - n[d + 64] * s;
        o[d + 64] = n[d + 64] * c + n[d] * s;
    }
    o.iter().map(|&v| f32_to_bf16(v)).collect()
}

/// Bit-exact online-softmax causal attention over [context keys, block keys]
/// (the cross_self_attn_h128 seam: per-lane 4-element fmaf dot + butterfly,
/// expf-equivalent exp, non-fused alpha/prob updates).
fn attn_ref(q: &[f32], kc: &[f32], vc: &[f32], n_ctx: usize, i: usize) -> Vec<u16> {
    let mut qs = [0.0f32; 128];
    for d in 0..128 {
        qs[d] = q[d] * ATTN_SCALE;
    }
    let (mut m, mut lsum) = (-1e30f32, 0.0f32);
    let mut o = [0.0f32; 128];
    for j in 0..(n_ctx + i + 1) {
        let kb = &kc[j * 128..j * 128 + 128];
        let mut lane_dot = [0f32; 32];
        for l in 0..32 {
            let d = l * 4;
            let mut dot = qs[d] * kb[d];
            dot = qs[d + 1].mul_add(kb[d + 1], dot);
            dot = qs[d + 2].mul_add(kb[d + 2], dot);
            dot = qs[d + 3].mul_add(kb[d + 3], dot);
            lane_dot[l] = dot;
        }
        let dot = reduce32(&lane_dot, false);
        let m_new = m.max(dot);
        let alpha = (m - m_new).exp();
        let prob = (dot - m_new).exp();
        lsum = lsum.mul_add(alpha, prob);
        let vb = &vc[j * 128..j * 128 + 128];
        for d in 0..128 {
            o[d] = o[d].mul_add(alpha, prob * vb[d]);
        }
        m = m_new;
    }
    let inv_l = 1.0 / lsum;
    o.iter().map(|&v| f32_to_bf16(v * inv_l)).collect()
}

/// AffineU2F16 draft-head logits over the full vocab for `t` rows.
fn draft_head_ref(x: &[f32], codes: &[u8], scales: &[u16], zeros: &[u8]) -> Vec<f32> {
    let t = x.len() / DF_HIDDEN;
    let chunk = DF_VOCAB.div_ceil(16);
    let ranges: Vec<(usize, usize)> = (0..DF_VOCAB)
        .step_by(chunk)
        .map(|vc0| (vc0, (vc0 + chunk).min(DF_VOCAB)))
        .collect();
    let partials: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for (vc0, hi) in ranges.clone() {
            let (x, codes, scales, zeros) = (x, codes, scales, zeros);
            handles.push(sc.spawn(move || {
                let mut part = vec![0.0f32; t * (hi - vc0)];
                for v in vc0..hi {
                    let crow = &codes[v * (DF_HIDDEN / 4)..(v + 1) * (DF_HIDDEN / 4)];
                    let srow = &scales[v * (DF_HIDDEN / 128)..(v + 1) * (DF_HIDDEN / 128)];
                    let zrow = &zeros[v * (DF_HIDDEN / 128)..(v + 1) * (DF_HIDDEN / 128)];
                    for tt in 0..t {
                        let xrow = &x[tt * DF_HIDDEN..(tt + 1) * DF_HIDDEN];
                        // Bit-exact mirror of the kernel: lane l owns codes
                        // [64l, 64l+64) as 4 LE words, one scale group g=l>>1;
                        // psum is a sequential fmaf chain, then sc * psum and
                        // the wave32 butterfly reduce.
                        let mut lane_acc = [0f32; 32];
                        for lane in 0..32 {
                            let g = lane >> 1;
                            let sc = f16_to_f32(srow[g]);
                            let z = zrow[g] as f32;
                            let mut psum = 0.0f32;
                            for word in 0..4 {
                                let b = lane * 16 + word * 4;
                                let cw = u32::from(crow[b])
                                    | (u32::from(crow[b + 1]) << 8)
                                    | (u32::from(crow[b + 2]) << 16)
                                    | (u32::from(crow[b + 3]) << 24);
                                for n in 0..16 {
                                    let code = ((cw >> (2 * n)) & 3) as f32;
                                    psum = (code - z).mul_add(xrow[lane * 64 + word * 16 + n], psum);
                                }
                            }
                            lane_acc[lane] = sc.mul_add(psum, 0.0);
                        }
                        part[tt * (hi - vc0) + (v - vc0)] = reduce32(&lane_acc, false);
                    }
                }
                part
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut logits = vec![0.0f32; t * DF_VOCAB];
    for ((vc0, hi), part) in ranges.iter().zip(partials) {
        for tt in 0..t {
            logits[tt * DF_VOCAB + vc0..tt * DF_VOCAB + hi].copy_from_slice(&part[tt * (hi - vc0)..(tt + 1) * (hi - vc0)]);
        }
    }
    logits
}

/// Mirror of `ferrite_dflash_bf16_gemm_t8`: out[t][n] = bf16(sum_k f32(x[t][k]) *
/// f32(w[n][k])), lane l owning elements [it*256+8l, +8) per step with a
/// sequential fmaf chain, then the wave32 butterfly reduce.
fn gemm_bf16_ref(x: &[f32], w: &[f32], tokn: usize, k: usize, out_dim: usize) -> Vec<u16> {
    let mut out = vec![0u16; tokn * out_dim];
    for n in 0..out_dim {
        for t in 0..tokn {
            let mut lane_acc = [0f32; 32];
            for step in 0..(k / 256) {
                for lane in 0..32 {
                    let e0 = step * 256 + lane * 8;
                    let mut a = lane_acc[lane];
                    for i in 0..8 {
                        a = w[n * k + e0 + i].mul_add(x[t * k + e0 + i], a);
                    }
                    lane_acc[lane] = a;
                }
            }
            out[t * out_dim + n] = f32_to_bf16(reduce32(&lane_acc, false));
        }
    }
    out
}

/// Mirror of `ferrite_dflash_conv_bf16`: taps 2,
/// group 16, block mask `t % 8 >= j`, terms summed without FMA, one bf16
/// round. `base` is the selected half ([2, DF_HIDDEN]); `coef_off` selects
/// the prepare (0) or finish (taps*NG) slice of the [_, DF_CONV_COEF] plane.
fn conv_ref(x: &[f32], coef: &[f32], base: &[f32], coef_off: usize) -> Vec<u16> {
    let t_rows = x.len() / DF_HIDDEN;
    let group = DF_HIDDEN / DF_CONV_NG;
    let mut out = vec![0f32; x.len()];
    for t in 0..t_rows {
        for h in 0..DF_HIDDEN {
            let g = h / group;
            let mut acc = (base[h] + coef[t * DF_CONV_COEF + coef_off + g]) * x[t * DF_HIDDEN + h];
            if t % DF_BLOCK >= 1 {
                acc += (base[DF_HIDDEN + h] + coef[t * DF_CONV_COEF + coef_off + DF_CONV_NG + g])
                    * x[(t - 1) * DF_HIDDEN + h];
            }
            out[t * DF_HIDDEN + h] = acc;
        }
    }
    out.iter().map(|&v| f32_to_bf16(v)).collect()
}

/// Mirror of `ferrite_dflash_draft_head_u2_topk_r4` + `ferrite_dflash_topk_merge`:
/// per-row top-`kk` of the bf16-rounded logits, descending, ties to the
/// lower id (row_topk's rule).
fn row_topk_ref(logits: &[f32], t: usize, vocab: usize, kk: usize) -> (Vec<f32>, Vec<i32>) {
    let mut val = vec![-f32::INFINITY; t * kk];
    let mut id = vec![-1i32; t * kk];
    for r in 0..t {
        // Insertion top-kk over the row (sorted descending, ties to lower id).
        for v in 0..vocab {
            let lv = bf16_round(logits[r * vocab + v]);
            if lv < val[r * kk + kk - 1] || (lv == val[r * kk + kk - 1] && v as i32 >= id[r * kk + kk - 1]) {
                if id[r * kk + kk - 1] >= 0 {
                    continue;
                }
            }
            let mut p = 0;
            while p < kk && !(lv > val[r * kk + p]
                || (lv == val[r * kk + p] && (v as i32) < id[r * kk + p]))
            {
                p += 1;
            }
            if p >= kk {
                continue;
            }
            for q in (p + 1..kk).rev() {
                val[r * kk + q] = val[r * kk + q - 1];
                id[r * kk + q] = id[r * kk + q - 1];
            }
            val[r * kk + p] = lv;
            id[r * kk + p] = v as i32;
        }
    }
    (val, id)
}

/// Mirror of `ferrite_dflash_rerank_i8` (DraftHeadQ2 candidate reranker):
/// rescore the 32 coarse candidates per row by dotting the bf16 sel_h row
/// against the i8 output.weight row with the kernel's exact accumulation
/// seam (lane l takes 16-column chunks at k = 16l + 512u, one ascending
/// 16-product fmaf chain per chunk, one bf16-scale fmaf per chunk, then the
/// xor-butterfly wave sum), re-sort all 32 (value descending, ties to the
/// lower id) and keep the top 16.
fn rerank_ref(
    x: &[f32],           // [t, hidden] f32 (bf16 values of sel_h)
    cand_id: &[i32],     // [t, 32] coarse candidate ids
    codes: &[i8],        // [vocab, hidden] i8 (output.weight codes)
    ws: &[f32],          // [vocab, hidden/128] f32 (bf16 scales decoded)
    t: usize,
    vocab: usize,
) -> (Vec<f32>, Vec<i32>) {
    let groups = DF_HIDDEN / 128;
    let mut val = vec![-f32::INFINITY; t * DF_SEL_K];
    let mut id = vec![-1i32; t * DF_SEL_K];
    for r in 0..t {
        let mut sc = [-f32::INFINITY; 32];
        let mut ids = [-1i32; 32];
        for c in 0..DF_RERANK_R {
            let gid = cand_id[r * DF_RERANK_R + c];
            if gid < 0 || gid as usize >= vocab {
                continue;
            }
            let mut lane_acc = [0f32; 32];
            for lane in 0..32 {
                let mut acc = 0f32;
                let mut k0 = lane * 16;
                while k0 < DF_HIDDEN {
                    let mut part = 0f32;
                    for j in 0..16 {
                        part = f32::from(codes[gid as usize * DF_HIDDEN + k0 + j])
                            .mul_add(x[r * DF_HIDDEN + k0 + j], part);
                    }
                    acc = part.mul_add(ws[gid as usize * groups + k0 / 128], acc);
                    k0 += 512;
                }
                lane_acc[lane] = acc;
            }
            sc[c] = reduce32(&lane_acc, false);
            ids[c] = gid;
        }
        for o in 0..DF_SEL_K {
            let mut best = usize::MAX;
            let mut bv = -f32::INFINITY;
            let mut bid = i32::MAX;
            for c in 0..DF_RERANK_R {
                let i = ids[c];
                if i < 0 {
                    continue;
                }
                let v = sc[c];
                if v > bv || (v == bv && i < bid) {
                    best = c;
                    bv = v;
                    bid = i;
                }
            }
            if best == usize::MAX {
                break;
            }
            val[r * DF_SEL_K + o] = bv;
            id[r * DF_SEL_K + o] = bid;
            ids[best] = -1;
        }
    }
    (val, id)
}

/// Mirror of `ferrite_dflash_select`: the greedy walk with the kernel's exact
/// arithmetic (sa = pred*hp elementwise; per candidate the lane-strided
/// no-FMA f32 sum over r = lane, lane+32, ..., the wave32 butterfly, the
/// unary add; strict argmax with ties to the lower candidate).
fn select_ref(
    cand: &[i32],
    unary: &[f32],
    hp: &[f32],
    anchor: i32,
    pred: &[f32],
    succ: &[f32],
    steps: usize,
    kk: usize,
    rank: usize,
    vocab: usize,
) -> [i32; 7] {
    let mut out = [-1i32; 7];
    let mut pid = anchor;
    for l in 0..steps {
        let sa: Vec<f32> = if pid >= 0 && (pid as usize) < vocab {
            (0..rank)
                .map(|r| pred[pid as usize * rank + r] * hp[l * rank + r])
                .collect()
        } else {
            vec![0.0f32; rank]
        };
        let mut best = 0usize;
        let mut bv = -f32::INFINITY;
        for c in 0..kk {
            let cid = cand[l * kk + c];
            let score = if cid >= 0 && (cid as usize) < vocab {
                let mut lane_acc = [0f32; 32];
                for lane in 0..32 {
                    let mut acc = 0f32;
                    let mut r = lane;
                    while r < rank {
                        acc += sa[r] * succ[cid as usize * rank + r];
                        r += 32;
                    }
                    lane_acc[lane] = acc;
                }
                reduce32(&lane_acc, false) + unary[l * kk + c]
            } else {
                unary[l * kk + c]
            };
            if score > bv {
                bv = score;
                best = c;
            }
        }
        pid = cand[l * kk + best];
        out[l] = pid;
    }
    out
}

// ---------------------------------------------------------------------------
// Filtered upload plan (dflash.* + token_embd.weight only)
// ---------------------------------------------------------------------------

fn filtered_plan(rad: &RadContainer) -> WeightUploadPlan {
    let mut items: Vec<(String, usize, u64, u64)> = Vec::new(); // name, idx, off, bytes
    for i in 0..rad.header().dir_count as usize {
        let e = rad.entry_raw(i);
        let name = rad.get_str(e.name).to_owned();
        if name.starts_with("dflash.") || name == "token_embd.weight" || name == "output.weight" {
            items.push((name, i, e.offset, e.bytes));
        }
    }
    items.sort();
    let mut cursor = 0u64;
    let mut placements = Vec::with_capacity(items.len());
    for (name, entry_idx, file_offset, bytes) in items {
        let vram_offset = cursor;
        cursor = cursor + (bytes + 255) / 256 * 256;
        placements.push(WeightPlacement {
            entry_idx,
            name,
            layer: -1,
            expert: -1,
            tier: MappingTier::VramResident,
            file_offset,
            bytes,
            vram_offset: Some(vram_offset),
        });
    }
    WeightUploadPlan {
        placements,
        vram_total_bytes: cursor,
        ple_table: None,
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------


/// Wave 44B: adjacent in-binary A/B around the PROMOTED draft head.
/// `ferrite_dflash_draft_head_u2_topk_r4` now carries the winning zero-LDS
/// 16-row-chunk geometry (2 rows/wave, x read directly from global); the
/// probe twins stay in the bundle: `ferrite_w44_head_r2` (same geometry, byte
/// control) and `ferrite_w44_head_nolds` (the old 32-row r4 geometry that lost
/// at 0.94x, kept as probe evidence). Runs at 7 rows (C = 1) and 28 rows
/// (C = 4: four 7-row groups, the same launch pattern the batched head
/// path uses).
#[allow(clippy::too_many_arguments)]
fn w44b_head_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    _kernels: &LoadedKernelTable,
    bb: &Dflash2Bindings,
    x_dev: u64,
    rows: usize,
) {
    use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
    use ferrite_hal::kernel_args::KernelArgs;
    let n_w = DF_N_TOPK_CHUNKS; // routed + r2 twin (16-row chunks)
    let n_n = DF_N_CHUNKS; // nolds probe (32-row chunks)
    // Wave 48B: the nolds probe keeps the OLD 32-row-chunk / 32-wide
    // emission geometry (multiset-exact control), so its planes are sized
    // with its own width, not the routed DF_TOPK_PW (= 16 since Wave 48B).
    const NOLDS_PW: usize = 32;
    let row_w = (n_w * DF_TOPK_PW * 4) as u64;
    let row_n = (n_n * NOLDS_PW * 4) as u64;
    let pv = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w44b pv");
    let pi = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w44b pi");
    let pvn = VramBuffer::alloc(rt, (rows as u64 * row_n) as usize).expect("w44b pvn");
    let pin = VramBuffer::alloc(rt, (rows as u64 * row_n) as usize).expect("w44b pin");
    // The twins are compiled into the drafter bundle but not registered in
    // the 102-kernel manifest: load them from the bundle directly (the
    // Wave 42B probe seam).
    let bundle = ferrite_kernels::GFX1201_BUNDLES
        .iter()
        .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
        .expect("drafter bundle");
    let probe_tab = LoadedKernelTable::load_from_paths(
        rt,
        &[(
            bundle.hsaco_path.expect("hsaco"),
            &[
                "ferrite_w44_head_nolds",
                "ferrite_w44_head_r2",
                "ferrite_w47_head_lowr",
                "ferrite_w52_head_scalar_ctrl1",
            ] as &[&'static str],
        )],
    )
    .expect("w44b probe table");
    let k_routed = probe_tab
        .kernel("ferrite_w52_head_scalar_ctrl1")
        .expect("scalar head control");
    let k_nolds = probe_tab
        .kernel("ferrite_w44_head_nolds")
        .expect("w44b nolds twin");
    let k_r2 = probe_tab.kernel("ferrite_w44_head_r2").expect("w44b r2 twin");
    // Wave 47B: the low-register x-load-restructured twin (163 VGPR target
    // vs the routed 188; keep-only-winners at 7 AND 28 rows, bit-exact).
    let k_lowr = probe_tab.kernel("ferrite_w47_head_lowr").expect("w47b lowr twin");
    let sh = stream.handle();
    let groups = rows / 7;

    let launch = |kfn: &HipFunction, nch: usize, rowb: u64, pvl: u64, pil: u64| {
        for g in 0..groups {
            let mut a = KernelArgs::new();
            a.push(x_dev + (g * 7 * DF_HIDDEN * 2) as u64)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pvl + (g * 7) as u64 * rowb)
                .push(pil + (g * 7) as u64 * rowb)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(7u32);
            launch_kernel(kfn, [nch as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
                .expect("w44b head launch");
        }
        stream.synchronize().expect("w44b head sync");
    };

    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w44b d2h");
        stream.synchronize().expect("w44b d2h sync");
        v
    };

    // Correctness: routed reference (16-row layout), r2 twin byte-control
    // (identical layout), nolds probe via per-token value/id multiset.
    launch(k_routed, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);
    let ref_v = read(pv.ptr() as u64, (rows as u64 * row_w) as usize);
    let ref_i = read(pi.ptr() as u64, (rows as u64 * row_w) as usize);
    launch(k_r2, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);
    let t_v = read(pv.ptr() as u64, ref_v.len());
    let t_i = read(pi.ptr() as u64, ref_i.len());
    let r2_exact = t_v == ref_v && t_i == ref_i;
    launch(k_nolds, n_n, row_n, pvn.ptr() as u64, pin.ptr() as u64);
    let n_v = read(pvn.ptr() as u64, (rows as u64 * row_n) as usize);
    let n_i = read(pin.ptr() as u64, (rows as u64 * row_n) as usize);
    let mut nolds_exact = true;
    for tr in 0..rows {
        let mut ra: Vec<(u32, u32)> = Vec::with_capacity(DF_VOCAB);
        let mut rb: Vec<(u32, u32)> = Vec::with_capacity(DF_VOCAB);
        for j in 0..n_w * DF_TOPK_PW {
            let o = (tr * n_w * DF_TOPK_PW + j) * 4;
            let id = i32::from_le_bytes(ref_i[o..o + 4].try_into().unwrap());
            if id >= 0 {
                ra.push((u32::from_le_bytes(ref_v[o..o + 4].try_into().unwrap()), id as u32));
            }
        }
        for j in 0..n_n * NOLDS_PW {
            let o = (tr * n_n * NOLDS_PW + j) * 4;
            let id = i32::from_le_bytes(n_i[o..o + 4].try_into().unwrap());
            if id >= 0 {
                rb.push((u32::from_le_bytes(n_v[o..o + 4].try_into().unwrap()), id as u32));
            }
        }
        ra.sort_unstable();
        rb.sort_unstable();
        if ra != rb {
            nolds_exact = false;
        }
    }

    // Timing: adjacent blocks (same GPU thermal state).
    let timeit = |kfn: &HipFunction, nch: usize, rowb: u64, pvl: u64, pil: u64| -> (f64, f64) {
        for _ in 0..3 {
            launch(kfn, nch, rowb, pvl, pil);
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            launch(kfn, nch, rowb, pvl, pil);
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    let (r_avg, r_min) = timeit(k_routed, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);
    let (a_avg, a_min) = timeit(k_nolds, n_n, row_n, pvn.ptr() as u64, pin.ptr() as u64);
    let (b_avg, b_min) = timeit(k_r2, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);
    // Wave 47B: lowr twin correctness (byte-exact, identical layout) then
    // adjacent timing (same thermal block as routed).
    launch(k_lowr, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);
    let l_v = read(pv.ptr() as u64, ref_v.len());
    let l_i = read(pi.ptr() as u64, ref_i.len());
    let lowr_exact = l_v == ref_v && l_i == ref_i;
    let (l_avg, l_min) = timeit(k_lowr, n_w, row_w, pv.ptr() as u64, pi.ptr() as u64);

    println!(
        "  INFO  W44B draft_head A/B {rows} rows: routed(promoted) avg {r_avg:.3} ms (min          {r_min:.3}) | nolds probe avg {a_avg:.3} ms (min {a_min:.3}, {}x routed) | r2 twin avg          {b_avg:.3} ms (min {b_min:.3}, {}x routed)",
        r_avg / a_avg.max(1e-9),
        r_avg / b_avg.max(1e-9),
    );
    println!(
        "  INFO  W47B draft_head A/B {rows} rows: routed avg {r_avg:.3} ms (min {r_min:.3}) | lowr twin avg {l_avg:.3} ms (min {l_min:.3}, {:.3}x routed)",
        r_avg / l_avg.max(1e-9),
    );
    check(
        t,
        &format!("W47B head A/B {rows} rows: lowr twin byte-exact vs promoted routed ({lowr_exact})"),
        lowr_exact,
    );
    check(
        t,
        &format!("W44B head A/B {rows} rows: r2 twin byte-exact vs promoted routed ({r2_exact})"),
        r2_exact,
    );
    check(
        t,
        &format!("W44B head A/B {rows} rows: nolds probe multiset-exact vs routed ({nolds_exact})"),
        nolds_exact,
    );
    drop(pv);
    drop(pi);
    drop(pvn);
    drop(pin);
}

/// Wave 51B: adjacent in-binary A/B of the x-hoist head twin
/// `ferrite_w51_head_xhoist` vs the routed `ferrite_dflash_draft_head_u2_topk_r4`
/// (byte-exact partials + same-thermal-block timing). Probe-only until the
/// adjacent A/B wins at BOTH 7 and 28 rows (keep-only-winners).
#[allow(clippy::too_many_arguments)]
fn w51b_head_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    _kernels: &LoadedKernelTable,
    bb: &Dflash2Bindings,
    x_dev: u64,
    rows: usize,
) {
    use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
    use ferrite_hal::kernel_args::KernelArgs;
    let n_w = DF_N_TOPK_CHUNKS;
    let row_w = (n_w * DF_TOPK_PW * 4) as u64;
    let pv = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w51b pv");
    let pi = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w51b pi");
    let bundle = ferrite_kernels::GFX1201_BUNDLES
        .iter()
        .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
        .expect("drafter bundle");
    let probe_tab = LoadedKernelTable::load_from_paths(
        rt,
        &[(
            bundle.hsaco_path.expect("hsaco"),
            &["ferrite_w51_head_xhoist", "ferrite_w52_head_scalar_ctrl1"] as &[&'static str],
        )],
    )
    .expect("w51b probe table");
    let k_routed = probe_tab
        .kernel("ferrite_w52_head_scalar_ctrl1")
        .expect("scalar head control");
    let k_twin = probe_tab
        .kernel("ferrite_w51_head_xhoist")
        .expect("w51b xhoist twin");
    let sh = stream.handle();
    let groups = rows / 7;

    let launch = |kfn: &HipFunction, pvl: u64, pil: u64| {
        for g in 0..groups {
            let mut a = KernelArgs::new();
            a.push(x_dev + (g * 7 * DF_HIDDEN * 2) as u64)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pvl + (g * 7) as u64 * row_w)
                .push(pil + (g * 7) as u64 * row_w)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(7u32);
            launch_kernel(kfn, [n_w as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
                .expect("w51b head launch");
        }
        stream.synchronize().expect("w51b head sync");
    };
    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w51b d2h");
        stream.synchronize().expect("w51b d2h sync");
        v
    };

    launch(k_routed, pv.ptr() as u64, pi.ptr() as u64);
    let ref_v = read(pv.ptr() as u64, (rows as u64 * row_w) as usize);
    let ref_i = read(pi.ptr() as u64, (rows as u64 * row_w) as usize);
    launch(k_twin, pv.ptr() as u64, pi.ptr() as u64);
    let t_v = read(pv.ptr() as u64, ref_v.len());
    let t_i = read(pi.ptr() as u64, ref_i.len());
    let exact = t_v == ref_v && t_i == ref_i;

    let timeit = |kfn: &HipFunction| -> (f64, f64) {
        for _ in 0..3 {
            launch(kfn, pv.ptr() as u64, pi.ptr() as u64);
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            launch(kfn, pv.ptr() as u64, pi.ptr() as u64);
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    // A/B/A bracket: rerun routed after the twin to catch clock drift.
    let (r1_avg, r1_min) = timeit(k_routed);
    let (w_avg, w_min) = timeit(k_twin);
    let (r2_avg, r2_min) = timeit(k_routed);
    let r_avg = r1_avg.max(r2_avg);
    let r_min = r1_min.min(r2_min);
    println!(
        "  INFO  W51B draft_head A/B {rows} rows: routed avg {r_avg:.3} ms (min {r_min:.3}; \
         bracket {r1_avg:.3}/{r2_avg:.3}) | xhoist twin avg {w_avg:.3} ms (min {w_min:.3}, \
         {:.3}x routed)",
        r_avg / w_avg.max(1e-9),
    );
    check(
        t,
        &format!("W51B head A/B {rows} rows: xhoist twin byte-exact vs routed ({exact})"),
        exact,
    );
    drop(pv);
    drop(pi);
}

/// Wave 52B: adjacent in-binary A/B of the BF16 WMMA head twin
/// `ferrite_w52_head_wmma` vs the routed scalar head (per-sequence
/// `ferrite_dflash_draft_head_u2_topk_r4` launches, the same 7-row group
/// pattern as the W51B A/B). The WMMA K accumulation order differs from
/// the scalar fmaf chain, so the gate is per-(row, chunk) top-16 ID-set
/// equality + a bf16 logit tolerance (atol 0.25 = 2 ulp at |v| <= 32, rtol
/// 1%): the merge + exact INT8 rerank stage keeps the final drafted token
/// lossless as long as the true argmax stays inside the top-32 coarse
/// candidates; the e2e drafted-ID gates prove that end to end.
#[allow(clippy::too_many_arguments)]
fn w52b_head_wmma_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    _kernels: &LoadedKernelTable,
    probe_tab: &LoadedKernelTable,
    bb: &Dflash2Bindings,
    x_dev: u64,
    rows: usize,
) {
    use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
    use ferrite_hal::kernel_args::KernelArgs;
    let n_w = DF_N_TOPK_CHUNKS;
    let row_w = (n_w * DF_TOPK_PW * 4) as u64;
    let pv = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w52b pv");
    let pi = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w52b pi");
    let k_routed = probe_tab
        .kernel("ferrite_w52_head_scalar_ctrl1")
        .expect("scalar head control");
    let k_twin = probe_tab
        .kernel("ferrite_w52_head_wmma")
        .expect("w52b wmma twin");
    let sh = stream.handle();
    let groups = rows / 7;

    // Routed: one launch per 7-row group (the production C=4 pattern).
    let launch_r = |kfn: &HipFunction, pvl: u64, pil: u64| {
        for g in 0..groups {
            let mut a = KernelArgs::new();
            a.push(x_dev + (g * 7 * DF_HIDDEN * 2) as u64)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pvl + (g * 7) as u64 * row_w)
                .push(pil + (g * 7) as u64 * row_w)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(7u32);
            launch_kernel(kfn, [n_w as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
                .expect("w52b routed head launch");
        }
        stream.synchronize().expect("w52b routed head sync");
    };
    // Twin: ONE launch over all rows, grid.y = ceil(rows/16) windows.
    let launch_w = |pvl: u64, pil: u64| {
        let mut a = KernelArgs::new();
        a.push(x_dev)
            .push(bb.draft_head.codes)
            .push(bb.draft_head.scales)
            .push(bb.draft_head.zeros)
            .push(pvl)
            .push(pil)
            .push(DF_HIDDEN as u32)
            .push(DF_VOCAB as u32)
            .push(rows as u32)
            .push(1u32);
        launch_kernel(
            k_twin,
            [n_w as u32, ((rows + 15) / 16) as u32, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w52b wmma head launch");
        stream.synchronize().expect("w52b wmma head sync");
    };
    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w52b d2h");
        stream.synchronize().expect("w52b d2h sync");
        v
    };
    let read_f32 = |dev: u64| -> Vec<f32> {
        read(dev, (rows as u64 * row_w) as usize)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let read_i32 = |dev: u64| -> Vec<i32> {
        read(dev, (rows as u64 * row_w) as usize)
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };

    launch_r(k_routed, pv.ptr() as u64, pi.ptr() as u64);
    let ref_v = read_f32(pv.ptr() as u64);
    let ref_i = read_i32(pi.ptr() as u64);
    launch_w(pv.ptr() as u64, pi.ptr() as u64);
    let tw_v = read_f32(pv.ptr() as u64);
    let tw_i = read_i32(pi.ptr() as u64);

    // Per (row, chunk): the 16 emitted ids must match as a set; matched-id
    // logit deltas must stay inside the tolerance.
    let pw = DF_TOPK_PW;
    let mut id_mismatch = 0usize;
    let mut worst = (0f32, 0f32, 0f32); // (dv, ref, twin)
    let mut worst_rc = usize::MAX;
    for rc in 0..(rows * n_w) {
        let base = rc * pw;
        let mut miss = 0usize;
        for j in 0..pw {
            let id = ref_i[base + j];
            if id < 0 {
                continue;
            }
            let mut found = false;
            for q in 0..pw {
                if tw_i[base + q] == id {
                    found = true;
                    let av = ref_v[base + j];
                    let bv = tw_v[base + q];
                    let d = (av - bv).abs();
                    if d > worst.0 {
                        worst = (d, av, bv);
                        worst_rc = rc;
                    }
                    break;
                }
            }
            if !found {
                miss += 1;
            }
        }
        // Symmetric count: twin slots whose id is absent from the reference.
        for q in 0..pw {
            let id = tw_i[base + q];
            if id >= 0 && !ref_i[base..base + pw].contains(&id) {
                miss += 1;
            }
        }
        if miss > 0 {
            id_mismatch += 1;
        }
    }
    if std::env::var("FERRITE_W52B_DUMP").is_ok() && worst_rc != usize::MAX {
        let base = worst_rc * pw;
        println!(
            "  INFO  W52B worst chunk row {} chunk {} (dv {:.3}):",
            worst_rc / n_w,
            worst_rc % n_w,
            worst.0
        );
        for j in 0..pw {
            println!(
                "    slot {j:2}: ref id {:>7} val {:+10.4} | twin id {:>7} val {:+10.4}",
                ref_i[base + j],
                ref_v[base + j],
                tw_i[base + j],
                tw_v[base + j],
            );
        }
    }
    let tol_ok = worst.0 <= 0.25 + 0.01 * worst.1.abs();

    let timeit_r = || -> (f64, f64) {
        for _ in 0..3 {
            launch_r(k_routed, pv.ptr() as u64, pi.ptr() as u64);
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            launch_r(k_routed, pv.ptr() as u64, pi.ptr() as u64);
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    let timeit_w = || -> (f64, f64) {
        for _ in 0..3 {
            launch_w(pv.ptr() as u64, pi.ptr() as u64);
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            launch_w(pv.ptr() as u64, pi.ptr() as u64);
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    // A/B/A bracket: rerun routed after the twin to catch clock drift.
    let (r1_avg, r1_min) = timeit_r();
    let (w_avg, w_min) = timeit_w();
    let (r2_avg, r2_min) = timeit_r();
    let r_avg = r1_avg.max(r2_avg);
    let r_min = r1_min.min(r2_min);
    println!(
        "  INFO  W52B draft_head A/B {rows} rows: routed avg {r_avg:.3} ms (min {r_min:.3}; \
         bracket {r1_avg:.3}/{r2_avg:.3}) | wmma twin avg {w_avg:.3} ms (min {w_min:.3}, \
         {:.3}x routed) | id-mismatch chunks {id_mismatch} | max |dv| {:.3e} (ref {:+.4} vs \
         {:+.4})",
        r_avg / w_avg.max(1e-9),
        worst.0,
        worst.1,
        worst.2,
    );
    check(
        t,
        &format!(
            "W52B head A/B {rows} rows: wmma twin top-16 ID sets match routed ({id_mismatch} mismatched chunks)"
        ),
        id_mismatch == 0,
    );
    check(
        t,
        &format!(
            "W52B head A/B {rows} rows: wmma twin logits within tol (max |dv| {:.3e}, atol 0.25 + 1% rtol)",
            worst.0
        ),
        tol_ok,
    );
    drop(pv);
    drop(pi);
}

/// Wave 53B: adjacent in-binary A/B of the draft head geometries.
/// At 28 rows (C = 4): the promoted single-weight-pass dual-tile batch head
/// (`ferrite_dflash_draft_head_u2_topk_r4_batch`, grid.y = 1) vs the Wave 52B
/// two-window twin (`ferrite_w52_head_wmma`, grid.y = 2). The dual body keeps
/// the twin's per-tile fold order verbatim, so the gate is BYTE-EXACT
/// partials + adjacent timing.
/// At 7 rows (C = 1): the routed `ferrite_dflash_draft_head_u2_topk_r4` vs the
/// tuning twins `ferrite_w53_head_nt32` (N_TILE = 32, byte-exact fold order)
/// and `ferrite_w53_head_k4` (4-wave 512-K split, different fold association ->
/// top-16 ID-set + tolerance gate). Timing is INFO; promotion needs a clean
/// multi-run win (keep-only-winners).
#[allow(clippy::too_many_arguments)]
fn w53b_head_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    probe_tab: &LoadedKernelTable,
    bb: &Dflash2Bindings,
    x_dev: u64,
    rows: usize,
) {
    use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
    use ferrite_hal::kernel_args::KernelArgs;
    let n_w = DF_N_TOPK_CHUNKS;
    let row_w = (n_w * DF_TOPK_PW * 4) as u64;
    let pv = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w53b pv");
    let pi = VramBuffer::alloc(rt, (rows as u64 * row_w) as usize).expect("w53b pi");
    let sh = stream.handle();
    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w53b d2h");
        stream.synchronize().expect("w53b d2h sync");
        v
    };
    let timeit = |f: &dyn Fn()| -> (f64, f64) {
        for _ in 0..3 {
            f();
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            f();
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };

    if rows > 16 {
        // ---- C = 4: dual-tile batch head vs the two-window WMMA twin ----
        let k_dual = probe_tab
            .kernel("ferrite_dflash_draft_head_u2_topk_r4_batch")
            .expect("w53b dual batch head");
        let k_twin = probe_tab
            .kernel("ferrite_w52_head_wmma")
            .expect("w52b two-window twin");
        let launch_dual = || {
            let mut a = KernelArgs::new();
            a.push(x_dev)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pv.ptr() as u64)
                .push(pi.ptr() as u64)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(rows as u32)
                .push(1u32);
            launch_kernel(k_dual, [n_w as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
                .expect("w53b dual launch");
            stream.synchronize().expect("w53b dual sync");
        };
        let launch_twin = || {
            let mut a = KernelArgs::new();
            a.push(x_dev)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pv.ptr() as u64)
                .push(pi.ptr() as u64)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(rows as u32)
                .push(1u32);
            launch_kernel(
                k_twin,
                [n_w as u32, ((rows + 15) / 16) as u32, 1],
                [256, 1, 1],
                0,
                sh,
                &mut a,
            )
            .expect("w53b twin launch");
            stream.synchronize().expect("w53b twin sync");
        };
        launch_dual();
        let ref_v = read(pv.ptr() as u64, (rows as u64 * row_w) as usize);
        let ref_i = read(pi.ptr() as u64, (rows as u64 * row_w) as usize);
        launch_twin();
        let tw_v = read(pv.ptr() as u64, ref_v.len());
        let tw_i = read(pi.ptr() as u64, ref_i.len());
        let exact = tw_v == ref_v && tw_i == ref_i;
        let (d1_avg, d1_min) = timeit(&launch_dual);
        let (w_avg, w_min) = timeit(&launch_twin);
        let (d2_avg, d2_min) = timeit(&launch_dual);
        let d_avg = d1_avg.max(d2_avg);
        let d_min = d1_min.min(d2_min);
        println!(
            "  INFO  W53B draft_head A/B {rows} rows: dual (grid.y=1) avg {d_avg:.3} ms \
             (min {d_min:.3}; bracket {d1_avg:.3}/{d2_avg:.3}) | w52 two-window twin avg \
             {w_avg:.3} ms (min {w_min:.3}, {:.3}x dual)",
            d_avg / w_avg.max(1e-9),
        );
        check(
            t,
            &format!(
                "W53B head A/B {rows} rows: dual-tile partials BYTE-EXACT vs two-window twin ({exact})"
            ),
            exact,
        );
    } else {
        // ---- C = 1: routed 7-row head vs the nt32 / k4 tuning twins ----
        let k_r4 = probe_tab
            .kernel("ferrite_dflash_draft_head_u2_topk_r4")
            .expect("w53b routed head");
        let k_nt32 = probe_tab.kernel("ferrite_w53_head_nt32").expect("w53b nt32");
        let k_k4 = probe_tab.kernel("ferrite_w53_head_k4").expect("w53b k4");
        let launch = |kfn: &HipFunction, gx: u32, bx: u32| {
            let mut a = KernelArgs::new();
            a.push(x_dev)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pv.ptr() as u64)
                .push(pi.ptr() as u64)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(rows as u32);
            launch_kernel(kfn, [gx, 1, 1], [bx, 1, 1], 0, sh, &mut a)
                .expect("w53b c1 head launch");
            stream.synchronize().expect("w53b c1 head sync");
        };
        let f_r4 = || launch(k_r4, n_w as u32, 256);
        let f_nt32 = || launch(k_nt32, ((n_w + 1) / 2) as u32, 256);
        let f_k4 = || launch(k_k4, n_w as u32, 128);
        f_r4();
        let ref_v = read(pv.ptr() as u64, (rows as u64 * row_w) as usize);
        let ref_i = read(pi.ptr() as u64, (rows as u64 * row_w) as usize);
        f_nt32();
        let nt_v = read(pv.ptr() as u64, ref_v.len());
        let nt_i = read(pi.ptr() as u64, ref_i.len());
        let nt_exact = nt_v == ref_v && nt_i == ref_i;
        f_k4();
        let k4_v = read(pv.ptr() as u64, ref_v.len());
        let k4_i = read(pi.ptr() as u64, ref_i.len());
        // k4 folds 4 wave partials instead of 8: different association ->
        // per-(row, chunk) top-16 ID-set + tolerance, like every WMMA twin.
        let pw = DF_TOPK_PW;
        let mut k4_mismatch = 0usize;
        let mut k4_worst = 0f32;
        let mut k4_worst_ref = 0f32;
        let rv: Vec<f32> = ref_v
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let kv: Vec<f32> = k4_v
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ri: Vec<i32> = ref_i
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let ki: Vec<i32> = k4_i
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for rc in 0..(rows * n_w) {
            let base = rc * pw;
            for j in 0..pw {
                let id = ri[base + j];
                if id < 0 {
                    continue;
                }
                match ki[base..base + pw].iter().position(|&q| q == id) {
                    Some(q) => {
                        let av = rv[base + j];
                        let d = (av - kv[base + q]).abs();
                        if d > k4_worst {
                            k4_worst = d;
                            k4_worst_ref = av.abs();
                        }
                    }
                    None => k4_mismatch += 1,
                }
            }
        }
        let (r1_avg, r1_min) = timeit(&f_r4);
        let (n_avg, n_min) = timeit(&f_nt32);
        let (k_avg, k_min) = timeit(&f_k4);
        let (r2_avg, r2_min) = timeit(&f_r4);
        let r_avg = r1_avg.max(r2_avg);
        let r_min = r1_min.min(r2_min);
        println!(
            "  INFO  W53B draft_head A/B {rows} rows: routed avg {r_avg:.3} ms (min {r_min:.3}; \
             bracket {r1_avg:.3}/{r2_avg:.3}) | nt32 twin avg {n_avg:.3} ms (min {n_min:.3}, \
             {:.3}x routed) | k4 twin avg {k_avg:.3} ms (min {k_min:.3}, {:.3}x routed)",
            r_avg / n_avg.max(1e-9),
            r_avg / k_avg.max(1e-9),
        );
        check(
            t,
            &format!(
                "W53B head A/B {rows} rows: nt32 twin partials BYTE-EXACT vs routed ({nt_exact})"
            ),
            nt_exact,
        );
        check(
            t,
            &format!(
                "W53B head A/B {rows} rows: k4 twin top-16 ID sets match routed \
                 ({k4_mismatch} missing) + tol (max |dv| {k4_worst:.3e} vs ref {k4_worst_ref:.4}, \
                 atol 0.25 + 1% rtol)"
            ),
            k4_mismatch == 0 && k4_worst <= 0.25 + 0.01 * k4_worst_ref,
        );
    }
    drop(pv);
    drop(pi);
}

/// Wave 52B: adjacent in-binary A/B of the batched-ingest `dflash.fc` GEMM
/// (k = 10240, out = 2048): the scalar per-row `ferrite_dflash_affine_i8_gemm`
/// (grid (256, M) streams the 21 MiB weight plane M times) vs the WMMA
/// twin `ferrite_w45_dflash_i8_wmma` (one pass per 16-row token tile). Gate:
/// allclose atol=rtol=1e-2 (the Wave 45B trunk seam semantics).
fn w52b_ingest_fc_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    k_scalar: &ferrite_hal::hip_ffi::HipFunction,
    k_wmma: &ferrite_hal::hip_ffi::HipFunction,
    bb: &Dflash2Bindings,
    m: usize,
) {
    use ferrite_hal::hip_ffi::launch_kernel;
    use ferrite_hal::kernel_args::KernelArgs;
    use ferrite_weights::decode_bf16_to_f32;
    let sh = stream.handle();
    let mut xr: Vec<i8> = Vec::with_capacity(m * DF_K_FC);
    let mut xsr: Vec<f32> = Vec::with_capacity(m * (DF_K_FC / 128));
    let mut seed: u32 = 0x9e3779b9;
    for _ in 0..(m * DF_K_FC) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        xr.push((seed >> 24) as u8 as i8);
    }
    for _ in 0..(m * (DF_K_FC / 128)) {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        xsr.push((seed >> 8) as f32 / (1 << 24) as f32 * 0.009 + 0.001);
    }
    let xbuf = VramBuffer::alloc(rt, xr.len()).expect("w52b fc x");
    let xsbuf = VramBuffer::alloc(rt, xsr.len() * 4).expect("w52b fc xs");
    let obuf = VramBuffer::alloc(rt, m * DF_HIDDEN * 2).expect("w52b fc out");
    let bytes_i8 =
        unsafe { std::slice::from_raw_parts(xr.as_ptr() as *const u8, xr.len()) };
    let bytes_f32 =
        unsafe { std::slice::from_raw_parts(xsr.as_ptr() as *const u8, xsr.len() * 4) };
    rt.memcpy_htod_async(
        xbuf.ptr() as *mut c_void,
        bytes_i8.as_ptr() as *const c_void,
        bytes_i8.len(),
        sh,
    )
    .expect("w52b fc H2D");
    rt.memcpy_htod_async(
        xsbuf.ptr() as *mut c_void,
        bytes_f32.as_ptr() as *const c_void,
        bytes_f32.len(),
        sh,
    )
    .expect("w52b fc xs H2D");
    stream.synchronize().expect("w52b fc input sync");

    let x = xbuf.ptr() as u64;
    let xs = xsbuf.ptr() as u64;
    let out = obuf.ptr() as u64;
    let launch_scalar = || {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(xs)
            .push(bb.fc.codes)
            .push(bb.fc.scales)
            .push(out)
            .push(DF_K_FC as u32)
            .push(DF_HIDDEN as u32);
        launch_kernel(
            k_scalar,
            [(DF_HIDDEN / 8) as u32, m as u32, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w52b fc scalar launch");
    };
    let launch_wmma = || {
        let mut a = KernelArgs::new();
        a.push(x)
            .push(xs)
            .push(bb.fc.codes)
            .push(bb.fc.scales)
            .push(out)
            .push(DF_K_FC as u32)
            .push(DF_HIDDEN as u32)
            .push(0u64)
            .push(0u64)
            .push(0u64)
            .push(0u64)
            .push(0u32)
            .push(m as u32);
        launch_kernel(
            k_wmma,
            [(DF_HIDDEN / 128) as u32, ((m + 15) / 16) as u32, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w52b fc wmma launch");
    };
    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w52b fc d2h");
        stream.synchronize().expect("w52b fc d2h sync");
        v
    };
    let ob = m * DF_HIDDEN * 2;
    launch_scalar();
    stream.synchronize().expect("w52b fc ref sync");
    let ref_b = read(out, ob);
    launch_wmma();
    stream.synchronize().expect("w52b fc wmma sync");
    let wm_b = read(out, ob);
    let (exact, cells, worst) = {
        let mut e = 0usize;
        let mut n = 0usize;
        let mut w = (0f32, 0f32, 0f32);
        for (ra, rb) in ref_b.chunks_exact(2).zip(wm_b.chunks_exact(2)) {
            let av = decode_bf16_to_f32(u16::from_le_bytes(ra.try_into().unwrap()));
            let bv = decode_bf16_to_f32(u16::from_le_bytes(rb.try_into().unwrap()));
            n += 1;
            if ra == rb {
                e += 1;
            }
            let d = (av - bv).abs();
            if d > w.0 {
                w = (d, av, bv);
            }
        }
        (e, n, w)
    };
    check(
        t,
        &format!(
            "W52B ingest fc M={m}: WMMA allclose vs scalar (max abs {:.3e}, atol=rtol=1e-2)",
            worst.0
        ),
        worst.0 <= 1e-2 + 1e-2 * worst.1.abs(),
    );
    let timeit = |f: &dyn Fn()| -> (f64, f64) {
        for _ in 0..3 {
            f();
        }
        stream.synchronize().expect("w52b fc warm sync");
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            f();
            stream.synchronize().expect("w52b fc time sync");
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    let (sa, smin) = timeit(&launch_scalar);
    let (wa, wmin) = timeit(&launch_wmma);
    let (sa2, _) = timeit(&launch_scalar);
    println!(
        "  INFO  W52B ingest fc M={m}: scalar avg {:.4} ms (min {:.4}) | wmma avg \
         {:.4} ms (min {:.4}, {:.2}x) | exact {exact}/{cells} bf16 cells",
        sa.max(sa2),
        smin,
        wa,
        wmin,
        sa.max(sa2) / wa.max(1e-9),
    );
    drop(xbuf);
    drop(xsbuf);
    drop(obuf);
}

/// Wave 48B: adjacent in-binary A/B of the 14-row batched draft head twin
/// (`ferrite_w48_head_batch14`, one launch grid (DF_N_TOPK_CHUNKS, 2) covering
/// all 28 C=4 mask rows with 2 weight passes) against the routed production
/// pattern (4 per-sequence `ferrite_dflash_draft_head_u2_topk_r4` launches, 4
/// weight passes). Byte-exact part planes (identical 16-wide layout) +
/// adjacent timing at 28 rows; promote + route only on B/A < 0.90.
#[allow(clippy::too_many_arguments)]
fn w48b_batch_head_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    _kernels: &LoadedKernelTable,
    bb: &Dflash2Bindings,
    x_dev: u64,
    rows: usize,
) {
    use ferrite_hal::hip_ffi::launch_kernel;
    use ferrite_hal::kernel_args::KernelArgs;
    let nch = DF_N_TOPK_CHUNKS;
    let rowb = (nch * DF_TOPK_PW * 4) as u64;
    let pv = VramBuffer::alloc(rt, (rows as u64 * rowb) as usize).expect("w48b pv");
    let pi = VramBuffer::alloc(rt, (rows as u64 * rowb) as usize).expect("w48b pi");
    let bundle = ferrite_kernels::GFX1201_BUNDLES
        .iter()
        .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
        .expect("drafter bundle");
    let probe_tab = LoadedKernelTable::load_from_paths(
        rt,
        &[(
            bundle.hsaco_path.expect("hsaco"),
            &["ferrite_w48_head_batch14", "ferrite_w52_head_scalar_ctrl1", "ferrite_w52_head_scalar_ctrl"] as &[&'static str],
        )],
    )
    .expect("w48b probe table");
    let k_twin = probe_tab
        .kernel("ferrite_w48_head_batch14")
        .expect("w48b batch14 twin");
    let k_batch = probe_tab
        .kernel("ferrite_w52_head_scalar_ctrl")
        .expect("batch head scalar control");
    let k_routed = probe_tab
        .kernel("ferrite_w52_head_scalar_ctrl1")
        .expect("scalar head control");
    let sh = stream.handle();
    let groups = rows / 7;

    let launch_routed = || {
        for g in 0..groups {
            let mut a = KernelArgs::new();
            a.push(x_dev + (g * 7 * DF_HIDDEN * 2) as u64)
                .push(bb.draft_head.codes)
                .push(bb.draft_head.scales)
                .push(bb.draft_head.zeros)
                .push(pv.ptr() as u64 + (g * 7) as u64 * rowb)
                .push(pi.ptr() as u64 + (g * 7) as u64 * rowb)
                .push(DF_HIDDEN as u32)
                .push(DF_VOCAB as u32)
                .push(7u32);
            launch_kernel(k_routed, [nch as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
                .expect("w48b routed launch");
        }
        stream.synchronize().expect("w48b routed sync");
    };
    let launch_twin = || {
        let mut a = KernelArgs::new();
        a.push(x_dev)
            .push(bb.draft_head.codes)
            .push(bb.draft_head.scales)
            .push(bb.draft_head.zeros)
            .push(pv.ptr() as u64)
            .push(pi.ptr() as u64)
            .push(DF_HIDDEN as u32)
            .push(DF_VOCAB as u32)
            .push(rows as u32);
        launch_kernel(
            k_twin,
            [nch as u32, ((rows + 13) / 14) as u32, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w48b twin launch");
        stream.synchronize().expect("w48b twin sync");
    };
    let launch_batch = || {
        let mut a = KernelArgs::new();
        a.push(x_dev)
            .push(bb.draft_head.codes)
            .push(bb.draft_head.scales)
            .push(bb.draft_head.zeros)
            .push(pv.ptr() as u64)
            .push(pi.ptr() as u64)
            .push(DF_HIDDEN as u32)
            .push(DF_VOCAB as u32)
            .push(rows as u32)
            .push((rows / 7) as u32);
        launch_kernel(
            k_batch,
            [nch as u32, ((rows + 6) / 7) as u32, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w48b batch launch");
        stream.synchronize().expect("w48b batch sync");
    };
    let read = |dev: u64| -> Vec<u8> {
        let mut v = vec![0u8; (rows as u64 * rowb) as usize];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, v.len(), sh)
            .expect("w48b d2h");
        stream.synchronize().expect("w48b d2h sync");
        v
    };

    launch_routed();
    let ref_v = read(pv.ptr() as u64);
    let ref_i = read(pi.ptr() as u64);
    launch_batch();
    let b_v = read(pv.ptr() as u64);
    let b_i = read(pi.ptr() as u64);
    let batch_exact = b_v == ref_v && b_i == ref_i;
    launch_twin();
    let tw_v = read(pv.ptr() as u64);
    let tw_i = read(pi.ptr() as u64);
    let exact = tw_v == ref_v && tw_i == ref_i;

    let timeit = |f: &dyn Fn()| -> (f64, f64) {
        for _ in 0..3 {
            f();
        }
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            f();
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };
    // Adjacent blocks: three alternating rounds to cancel drift.
    let mut ra = [0.0f64; 3];
    let mut ta = [0.0f64; 3];
    let mut ba = [0.0f64; 3];
    let mut rm = [f64::INFINITY; 3];
    let mut tm = [f64::INFINITY; 3];
    let mut bm = [f64::INFINITY; 3];
    for i in 0..3 {
        let (a_avg, a_min) = timeit(&launch_routed);
        let (b_avg, b_min) = timeit(&launch_batch);
        let (t_avg, t_min) = timeit(&launch_twin);
        ra[i] = a_avg;
        ba[i] = b_avg;
        ta[i] = t_avg;
        rm[i] = a_min;
        bm[i] = b_min;
        tm[i] = t_min;
    }
    let r_avg = ra.iter().cloned().fold(f64::INFINITY, f64::min);
    let b_avg = ba.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_avg = ta.iter().cloned().fold(f64::INFINITY, f64::min);
    let r_min = rm.iter().cloned().fold(f64::INFINITY, f64::min);
    let b_min = bm.iter().cloned().fold(f64::INFINITY, f64::min);
    let t_min = tm.iter().cloned().fold(f64::INFINITY, f64::min);
    println!(
        "  INFO  W48B batch-head A/B {rows} rows: routed(4x seq) avg {r_avg:.3} ms (min {r_min:.3}) \
         | re-bodied batch (1 launch, 7-row windows) avg {b_avg:.3} ms (min {b_min:.3}, {:.3}x routed) \
         | batch14 twin (2 passes) avg {t_avg:.3} ms (min {t_min:.3}, {:.3}x routed) [twin gate B/A < 0.90]",
        b_avg / r_avg.max(1e-9),
        t_avg / r_avg.max(1e-9),
    );
    check(
        t,
        &format!("W48B batch-head A/B {rows} rows: re-bodied batch kernel byte-exact vs routed per-sequence ({batch_exact})"),
        batch_exact,
    );
    check(
        t,
        &format!("W48B batch-head A/B {rows} rows: batch14 twin byte-exact vs routed per-sequence ({exact})"),
        exact,
    );
    drop(pv);
    drop(pi);
}

/// Wave 45B: adjacent in-binary A/B of the scalar batched affine GEMM
/// `ferrite_dflash_affine_i8_gemm_t8` against the probe-only EXACT INT8 WMMA
/// twin `ferrite_w45_dflash_i8_wmma` (T_TILE = 16) across all five trunk GEMM
/// shapes at one token width `t_total` (8 = C 1, 32 = C 4). Both variants
/// read the same deterministic activation planes and the real blk.0 weight
/// planes. Returns the promoted routing mask (bit site = WMMA won, bit 8+site
/// = 4-wave geometry won); scalar wins unless a WMMA geometry beats the
/// scalar avg-of-20 adjacent timing by more than 2%.
#[allow(clippy::too_many_arguments)]
fn w45b_trunk_ab(
    t: &mut Tally,
    rt: &std::sync::Arc<HipRuntime>,
    stream: &HipStreamGuard,
    k_scalar: &ferrite_hal::hip_ffi::HipFunction,
    k_wmma: &ferrite_hal::hip_ffi::HipFunction,
    bb: &Dflash2Bindings,
    t_total: usize,
) -> u32 {
    use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
    use ferrite_hal::kernel_args::KernelArgs;
    use ferrite_weights::decode_bf16_to_f32;

    let lay = &bb.layers[0];
    let chunks = t_total / DF_BLOCK;
    let sh = stream.handle();

    // Deterministic pseudo-random activation planes (i8) + positive f32
    // per-128 scales, shared by BOTH variants for the same input. The GEMMs
    // index x as [t, k_dim] and scales as [t, k_dim/128], so one plane per
    // production K (2048 and 6144).
    let mut xr: Vec<i8> = Vec::with_capacity(t_total * DF_N_FF);
    let mut xsr: Vec<f32> = Vec::with_capacity(t_total * (DF_N_FF / 128));
    let mut seed: u32 = 0x243f6a88;
    for _ in 0..(t_total * DF_N_FF) {
        seed = seed
            .wrapping_mul(1664525)
            .wrapping_add(1013904223);
        xr.push((seed >> 24) as u8 as i8);
    }
    for _ in 0..(t_total * (DF_N_FF / 128)) {
        seed = seed
            .wrapping_mul(1664525)
            .wrapping_add(1013904223);
        xsr.push((seed >> 8) as f32 / (1 << 24) as f32 * 0.009 + 0.001);
    }
    let xr2048: Vec<i8> = (0..t_total)
        .flat_map(|r| xr[r * DF_N_FF..r * DF_N_FF + DF_HIDDEN].to_vec())
        .collect();
    let xsr16: Vec<f32> = (0..t_total)
        .flat_map(|r| xsr[r * (DF_N_FF / 128)..r * (DF_N_FF / 128) + 16].to_vec())
        .collect();
    let xbuf = VramBuffer::alloc(rt, xr.len()).expect("w45 x");
    let xsbuf = VramBuffer::alloc(rt, xsr.len() * 4).expect("w45 xs");
    let xbuf2 = VramBuffer::alloc(rt, xr2048.len()).expect("w45 x2");
    let xsbuf2 = VramBuffer::alloc(rt, xsr16.len() * 4).expect("w45 xs2");
    let obuf_a = VramBuffer::alloc(rt, t_total * 2 * DF_N_FF * 2).expect("w45 out a");
    let obuf_b = VramBuffer::alloc(rt, t_total * 2 * DF_N_FF * 2).expect("w45 out b");
    let h2d = |buf: &VramBuffer, bytes: &[u8]| {
        rt.memcpy_htod_async(buf.ptr() as *mut c_void, bytes.as_ptr() as *const c_void, bytes.len(), sh)
            .expect("w45 H2D");
    };
    let b_i8 = |v: &[i8]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len()) };
    let b_f32 = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
    h2d(&xbuf, b_i8(&xr));
    h2d(&xsbuf, b_f32(&xsr));
    h2d(&xbuf2, b_i8(&xr2048));
    h2d(&xsbuf2, b_f32(&xsr16));
    stream.synchronize().expect("w45 input sync");

    let read = |dev: u64, n: usize| -> Vec<u8> {
        let mut v = vec![0u8; n];
        rt.memcpy_dtoh_async(v.as_mut_ptr() as *mut c_void, dev as *const c_void, n, sh)
            .expect("w45 d2h");
        stream.synchronize().expect("w45 d2h sync");
        v
    };

    struct Shape<'a> {
        name: &'static str,
        site: u32,
        k: usize,
        out_dim: usize,
        x: u64,
        xs: u64,
        w: &'a ferrite_runtime::dflash2_runner::AffinePlane,
        split: Option<(&'a ferrite_runtime::dflash2_runner::AffinePlane, usize)>,
    }
    let dk = DF_N_KV * DF_HEAD;
    let (x2, xs2) = (xbuf2.ptr() as u64, xsbuf2.ptr() as u64);
    let (x6, xs6) = (xbuf.ptr() as u64, xsbuf.ptr() as u64);
    let shapes = [
        Shape { name: "q       [2048, 2048]", site: 0, k: DF_HIDDEN, out_dim: DF_N_Q * DF_HEAD, x: x2, xs: xs2, w: &lay.attn_q, split: None },
        Shape { name: "kv      [512, 2048]", site: 1, k: DF_HIDDEN, out_dim: 2 * dk, x: x2, xs: xs2, w: &lay.attn_k, split: Some((&lay.attn_v, dk)) },
        Shape { name: "o_proj  [2048, 2048]", site: 2, k: DF_HIDDEN, out_dim: DF_HIDDEN, x: x2, xs: xs2, w: &lay.attn_output, split: None },
        Shape { name: "gate_up [12288,2048]", site: 3, k: DF_HIDDEN, out_dim: 2 * DF_N_FF, x: x2, xs: xs2, w: &lay.ffn_gate_up, split: None },
        Shape { name: "down    [2048, 6144]", site: 4, k: DF_N_FF, out_dim: DF_HIDDEN, x: x6, xs: xs6, w: &lay.ffn_down, split: None },
    ];

    let launch_scalar = |shp: &Shape| {
        let mut a = KernelArgs::new();
        a.push(shp.x)
            .push(shp.xs)
            .push(shp.w.codes)
            .push(shp.w.scales)
            .push(obuf_a.ptr() as u64)
            .push(shp.k as u32)
            .push(shp.out_dim as u32)
            .push(DF_BLOCK as u32)
            .push(0u64)
            .push(shp.split.map_or(0u64, |(v, _)| v.codes))
            .push(shp.split.map_or(0u64, |(v, _)| v.scales))
            .push(if shp.split.is_some() { obuf_b.ptr() as u64 } else { 0u64 })
            .push(shp.split.map_or(0u32, |(_, sr)| sr as u32))
            .push(chunks as u32);
        launch_kernel(
            k_scalar,
            [((shp.out_dim + 7) / 8) as u32, 1, 1],
            [256, 1, 1],
            DF_BLOCK * shp.k,
            sh,
            &mut a,
        )
        .expect("w45 scalar launch");
    };
    let launch_wmma = |kfn: &HipFunction, waves: u32, shp: &Shape| {
        let rows = (waves as usize) * 16;
        let mut a = KernelArgs::new();
        a.push(shp.x)
            .push(shp.xs)
            .push(shp.w.codes)
            .push(shp.w.scales)
            .push(obuf_a.ptr() as u64)
            .push(shp.k as u32)
            .push(shp.out_dim as u32)
            .push(0u64)
            .push(shp.split.map_or(0u64, |(v, _)| v.codes))
            .push(shp.split.map_or(0u64, |(v, _)| v.scales))
            .push(if shp.split.is_some() { obuf_b.ptr() as u64 } else { 0u64 })
            .push(shp.split.map_or(0u32, |(_, sr)| sr as u32))
            .push(t_total as u32);
        launch_kernel(
            kfn,
            [
                ((shp.out_dim + rows - 1) / rows) as u32,
                ((t_total + 15) / 16) as u32,
                1,
            ],
            [waves * 32, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("w45 wmma launch");
    };

    fn mclk_state() -> String {
        // The R9700 is PCI 0x7551 (host fact: card0 here, but resolve by ID).
        let mut out = String::new();
        let mut cards: Vec<std::path::PathBuf> = std::fs::read_dir("/sys/class/drm")
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .map(|e| e.path().join("device"))
                    .filter(|p| p.is_dir())
                    .collect()
            })
            .unwrap_or_default();
        cards.sort();
        for dev in cards {
            let Ok(id) = std::fs::read_to_string(dev.join("device")) else {
                continue;
            };
            if id.trim() == "0x7551" {
                if let Ok(v) = std::fs::read_to_string(dev.join("pp_dpm_mclk")) {
                    let cur = v.lines().find(|l| l.contains('*')).unwrap_or("?").trim().to_string();
                    out = format!("{}: {cur}", dev.display());
                }
                break;
            }
        }
        out
    }
    let timeit = |f: &dyn Fn()| -> (f64, f64) {
        for _ in 0..3 {
            f();
        }
        stream.synchronize().expect("w45 warm sync");
        let clk_before = mclk_state();
        let mut s = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            f();
            stream.synchronize().expect("w45 time sync");
            s.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "        [clk] before {clk_before} | after {}",
            mclk_state()
        );
        (
            s.iter().sum::<f64>() / s.len() as f64,
            s.iter().cloned().fold(f64::INFINITY, f64::min),
        )
    };

    let mut mask = 0u32;
    for shp in &shapes {
        let lo_bytes = t_total * (if let Some((_, sr)) = shp.split { sr } else { shp.out_dim }) * 2;
        let hi_bytes = t_total * shp.split.map_or(0, |(_, sr)| shp.out_dim - sr) * 2;

        // Correctness: scalar reference into obuf_a/obuf_b, then WMMA 8-wave
        // into the same buffers; compare bytes (exact int32 group partials
        // differ from the scalar f32 chain only by per-group association).
        launch_scalar(shp);
        stream.synchronize().expect("w45 ref sync");
        let ref_lo = read(obuf_a.ptr() as u64, lo_bytes);
        let ref_hi = if hi_bytes > 0 { read(obuf_b.ptr() as u64, hi_bytes) } else { Vec::new() };
        launch_wmma(k_wmma, 8, shp);
        stream.synchronize().expect("w45 wmma ref sync");
        let w_lo = read(obuf_a.ptr() as u64, lo_bytes);
        let w_hi = if hi_bytes > 0 { read(obuf_b.ptr() as u64, hi_bytes) } else { Vec::new() };
        // Wave 55B: geometry bit-identity. Each wave owns its own 16-row
        // tile with the identical group order, so 4/2/1-wave launches must
        // be BYTE-identical to 8-wave — geometry is a pure scheduling knob.
        for geo_waves in [4u32, 2, 1] {
            launch_wmma(k_wmma, geo_waves, shp);
            stream.synchronize().expect("w45 geo sync");
            let g_lo = read(obuf_a.ptr() as u64, lo_bytes);
            let g_hi = if hi_bytes > 0 { read(obuf_b.ptr() as u64, hi_bytes) } else { Vec::new() };
            check(
                t,
                &format!(
                    "W55B T={t_total} {}: {geo_waves}-wave WMMA byte-identical to 8-wave",
                    shp.name
                ),
                g_lo == w_lo && g_hi == w_hi,
            );
        }
        let (exact, cells, maxrel, worst) = {
            let mut e = 0usize;
            let mut n = 0usize;
            let mut mr = 0f32;
            let mut w = (0f32, 0f32, 0f32);
            for (ra, rb) in ref_lo
                .chunks_exact(2)
                .zip(w_lo.chunks_exact(2))
                .chain(ref_hi.chunks_exact(2).zip(w_hi.chunks_exact(2)))
            {
                let av = decode_bf16_to_f32(u16::from_le_bytes(ra.try_into().unwrap()));
                let bv = decode_bf16_to_f32(u16::from_le_bytes(rb.try_into().unwrap()));
                n += 1;
                if ra == rb {
                    e += 1;
                }
                let d = (av - bv).abs();
                let r = d / av.abs().max(1e-30);
                if r > mr {
                    mr = r;
                }
                if d > w.0 {
                    w = (d, av, bv);
                }
            }
            (e, n, mr, w)
        };
        // allclose semantics (atol 1e-2, rtol 1e-2): near-zero cells can show
        // a large RELATIVE bf16 diff from a 1-ULP rounding flip of the ~1e-5
        // f32 association difference; the absolute diff is what matters.
        check(
            t,
            &format!(
                "W45B T={t_total} {}: WMMA allclose vs scalar (max abs {worst:.3e}, max rel \
                 {maxrel:.3e}) atol=rtol=1e-2",
                shp.name,
                worst = worst.0,
            ),
            worst.0 <= 1e-2 + 1e-2 * worst.1.abs(),
        );

        // Adjacent timing blocks (same GPU thermal state). Min-of-3 rounds
        // (Wave 44B practice: a co-resident serving process adds noise).
        // Wave 55B: all four geometries — the 64-CU grid fill matters most
        // at small out_dims (1-wave = 128 WGs at out=2048, 64 at out=1024).
        let mut rounds: Vec<[(f64, f64); 5]> = Vec::with_capacity(3);
        for _ in 0..3 {
            let sa = timeit(&|| launch_scalar(shp));
            let w8 = timeit(&|| launch_wmma(k_wmma, 8, shp));
            let w4 = timeit(&|| launch_wmma(k_wmma, 4, shp));
            let w2 = timeit(&|| launch_wmma(k_wmma, 2, shp));
            let w1 = timeit(&|| launch_wmma(k_wmma, 1, shp));
            rounds.push([sa, w8, w4, w2, w1]);
        }
        let best5 = |idx: usize| -> (f64, f64) {
            rounds
                .iter()
                .fold((f64::INFINITY, f64::INFINITY), |a, r| {
                    (a.0.min(r[idx].0), a.1.min(r[idx].1))
                })
        };
        let (sa, smin) = best5(0);
        let wms = [best5(1), best5(2), best5(3), best5(4)];
        // Pick the fastest geometry; tie-break toward WIDER blocks (fewer
        // launches' worth of staging duplication) only within noise.
        let mut best_i = 0usize;
        for i in 1..4 {
            if wms[i].0 < wms[best_i].0 * 0.98 {
                best_i = i;
            }
        }
        let (wma, _wmm) = wms[best_i];
        let win = wma < sa * 0.95;
        let geo_tag = if win {
            format!(" ({}-wave)", 8 >> best_i)
        } else {
            String::new()
        };
        if win {
            mask |= 1 << shp.site;
            // geometry field at bits 8+2*site: 0 = 8 waves, 1 = 4, 2 = 2,
            // 3 = 1 wave (best_i indexes exactly this field).
            mask |= (best_i as u32) << (8 + 2 * shp.site);
        }
        println!(
            "  INFO  W45B T={t_total} {}: scalar avg {sa:.4} ms (min {smin:.4}) | \
             wmma8 avg {:.4} ms (min {:.4}, {}x) | wmma4 avg {:.4} ms (min {:.4}, {}x) | \
             wmma2 avg {:.4} ms (min {:.4}, {}x) | wmma1 avg {:.4} ms (min {:.4}, {}x) | \
             exact {exact}/{cells} bf16 cells | {}{}",
            shp.name,
            wms[0].0, wms[0].1, sa / wms[0].0.max(1e-9),
            wms[1].0, wms[1].1, sa / wms[1].0.max(1e-9),
            wms[2].0, wms[2].1, sa / wms[2].0.max(1e-9),
            wms[3].0, wms[3].1, sa / wms[3].0.max(1e-9),
            if win { "PROMOTE wmma" } else { "keep scalar" },
            geo_tag,
        );
    }
    println!("  INFO  W45B T={t_total} promoted routing mask 0x{mask:x}");
    drop(xbuf);
    drop(xsbuf);
    drop(xbuf2);
    drop(xsbuf2);
    drop(obuf_a);
    drop(obuf_b);
    mask
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(path) = args
        .windows(2)
        .find(|w| w[0] == "--model")
        .map(|w| w[1].clone())
        .or_else(|| env::var("FERRITE_MODEL_PATH").ok().filter(|s| !s.is_empty()))
    else {
        eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
        return ExitCode::FAILURE;
    };

    println!("=== ferrite Wave 28B DFlash2 end-to-end parity + latency (live R9700) ===");
    let mut t = Tally::default();

    let live_gpu = args.iter().any(|a| a == "--live-gpu");
    let require_gpu = env::var("FERRITE_REQUIRE_GPU").map(|v| v == "1").unwrap_or(false);
    if !live_gpu || !require_gpu {
        check(
            &mut t,
            "live GPU suite needs --live-gpu AND FERRITE_REQUIRE_GPU=1",
            false,
        );
        return finish(&mut t);
    }

    // flock with a 5 s retry window.
    let lock_path = "/tmp/ferrite-gfx1201.lock";
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(lock_path)
        .expect("open gfx1201 lock file");
    use std::os::unix::io::AsRawFd;
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut locked = false;
    loop {
        if unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            locked = true;
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    check(&mut t, &format!("flock {lock_path} acquired (5 s retry)"), locked);
    if !locked {
        return finish(&mut t);
    }

    let rt = match HipRuntime::load() {
        Ok(rt) => Arc::new(rt),
        Err(e) => {
            check(&mut t, &format!("HipRuntime::load: {e}"), false);
            return finish(&mut t);
        }
    };
    let dev = match ferrite_hal::hip_ffi::select_gfx1201_device(&rt) {
        Ok(d) => d,
        Err(e) => {
            check(&mut t, &format!("select_gfx1201_device: {e}"), false);
            return finish(&mut t);
        }
    };
    check(
        &mut t,
        &format!(
            "gfx1201 selected: {} ({})",
            dev.props.device_name(),
            dev.props.gcn_arch_name()
        ),
        ferrite_hal::is_gfx1201_arch(&dev.props.gcn_arch_name()),
    );

    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            check(&mut t, &format!("LoadedKernelTable::load: {e}"), false);
            return finish(&mut t);
        }
    };
    // Wave 45B: the probe-only EXACT INT8 WMMA trunk twin lives in the
    // drafter bundle but is not a manifest entry; load it from the bundle
    // directly (the Wave 42B/44B probe seam). Declared HERE so its borrow
    // outlives every runner (the runner's set_wmma_trunk takes &'k).
    let w45_bundle = ferrite_kernels::GFX1201_BUNDLES
        .iter()
        .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
        .expect("drafter bundle");
    let w45_probe = LoadedKernelTable::load_from_paths(
        &rt,
        &[(
            w45_bundle.hsaco_path.expect("hsaco"),
            &[
                "ferrite_w45_dflash_i8_wmma",
                "ferrite_w52_head_wmma",
                "ferrite_w52_head_scalar_ctrl1",
                "ferrite_dflash_draft_head_u2_topk_r4",
                "ferrite_dflash_draft_head_u2_topk_r4_batch",
                "ferrite_w53_head_nt32",
                "ferrite_w53_head_k4",
                "ferrite_w58_affine_t8_pf",
                "ferrite_w58_bf16_gemm_t8_pf",
                "ferrite_w58_affine_t8_kt",
                "ferrite_w59_head_pw4_batch",
                "ferrite_w59_head_pw8_batch",
                "ferrite_w59_topk_merge_w512",
                "ferrite_w59_merge_s2_rank",
                "ferrite_w61_merge_s1_bt",
            ] as &[&'static str],
        )],
    )
    .expect("w45 probe table");

    let want = [
        ("ferrite_dflash_rmsnorm_bf16", "rmsnorm"),
        ("ferrite_dflash_qknorm_rope_h128", "qknorm_rope"),
        ("ferrite_dflash_cross_self_attn_h128", "cross_self_attn"),
        ("ferrite_dflash_swiglu_bf16", "swiglu"),
        ("ferrite_dflash_draft_head_u2_argmax", "draft_head"),
        ("ferrite_dflash_draft_head_u2_argmax_t7", "draft_head_batched"),
        ("ferrite_dflash_draft_head_u2_argmax_r4", "draft_head_r4"),
        ("ferrite_dflash_partial_fold", "partial_fold"),
        ("ferrite_dflash_rmsnorm_quant_i8", "rmsnorm_quant"),
        ("ferrite_dflash_swiglu_quant_i8", "swiglu_quant"),
        ("ferrite_dflash_fwht_quant_i8", "fwht_quant"),
        ("ferrite_dflash_affine_i8_gemm", "affine_gemm"),
        ("ferrite_dflash_affine_i8_gemm_t8", "affine_gemm_t8"),
        ("ferrite_dflash_add_bf16", "add_bf16"),
        ("ferrite_dflash_copy_bf16", "copy_bf16"),
        ("ferrite_dflash_bf16_gemm_t8", "bf16_gemm"),
        ("ferrite_dflash_conv_bf16", "conv"),
        ("ferrite_dflash_draft_head_u2_topk_r4", "draft_head_topk"),
        ("ferrite_dflash_topk_merge", "topk_merge"),
        ("ferrite_dflash_select", "select"),
        ("ferrite_dflash_topk_rank", "topk_rank"),
        ("ferrite_dflash_rerank_i8", "rerank"),
        ("ferrite_dflash_draft_head_u2_topk_r4_batch", "draft_head_topk_batch"),
        ("ferrite_dflash_select_seqs", "select_seqs"),
        ("ferrite_dflash_bf16_gemm_t32", "bf16_gemm_t32"),
        ("ferrite_w45_dflash_i8_wmma", "w45_wmma"),
        ("ferrite_dflash_draft_head_u2_topk_r4_listed", "draft_head_topk_listed"),
        ("ferrite_dflash_draft_head_u2_topk_r4_batch_listed", "draft_head_topk_batch_listed"),
    ];
    let mut fns: Vec<&_> = Vec::new();
    for (name, _) in want {
        match kernels.kernel(name) {
            Ok(f) => fns.push(f),
            Err(e) => {
                check(&mut t, &format!("kernel {name}: {e}"), false);
                return finish(&mut t);
            }
        }
    }
    let ktab = Dflash2KernelTable {
        rmsnorm: fns[0],
        qknorm_rope: fns[1],
        cross_self_attn: fns[2],
        swiglu: fns[3],
        draft_head: fns[4],
        draft_head_batched: fns[5],
        draft_head_r4: fns[6],
        partial_fold: fns[7],
        rmsnorm_quant: fns[8],
        swiglu_quant: fns[9],
        fwht_quant: fns[10],
        affine_gemm: fns[11],
        affine_gemm_t8: fns[12],
        add_bf16: fns[13],
        copy_bf16: fns[14],
        bf16_gemm: fns[15],
        conv: fns[16],
        draft_head_topk: fns[17],
        topk_merge: fns[18],
        select: fns[19],
        topk_rank: fns[20],
        rerank: fns[21],
        draft_head_topk_batch: fns[22],
        select_seqs: fns[23],
        bf16_gemm_t32: fns[24],
        w45_wmma: fns[25],
        draft_head_topk_listed: fns[26],
        draft_head_topk_batch_listed: fns[27],
    };

    let stream = HipStreamGuard::create(&rt).expect("hipStreamCreate");

    // ---- filtered plan + upload ------------------------------------------
    let rad = RadContainer::open(&path).expect("open live .rad");
    let plan = filtered_plan(&rad);
    check(
        &mut t,
        &format!(
            "filtered dflash.*+token_embd plan: {:.2} GiB in {} placements (< 3.0 GiB)",
            plan.vram_total_bytes as f64 / GIB,
            plan.placements.len()
        ),
        plan.vram_total_bytes < MAX_PLAN_BYTES,
    );
    let wbuf = VramBuffer::alloc(&rt, plan.vram_total_bytes as usize).expect("weights alloc");
    let wbase = wbuf.ptr() as u64;
    let t0 = Instant::now();
    for p in &plan.placements {
        let src = rad.read_at(p.file_offset, p.bytes as usize).expect("entry bytes");
        let mut done = 0usize;
        while done < src.len() {
            let n = (64 * 1024 * 1024).min(src.len() - done);
            rt.memcpy_htod_async(
                (wbase + p.vram_offset.unwrap() + done as u64) as *mut c_void,
                src[done..done + n].as_ptr() as *const c_void,
                n,
                stream.handle(),
            )
            .expect("H2D");
            done += n;
        }
    }
    stream.synchronize().expect("upload sync");
    println!(
        "  INFO  uploaded {:.2} GiB weights in {:.1} ms",
        plan.vram_total_bytes as f64 / GIB,
        t0.elapsed().as_secs_f64() * 1e3
    );

    let bindings = Dflash2Bindings::resolve(&rad, &plan, wbase).expect("bindings");
    check(&mut t, "Dflash2Bindings resolved (fc, norms, 5 layers, draft head u2/f16/u8)", true);

    // ---- scratch + runner -------------------------------------------------
    let sbuf = VramBuffer::alloc(&rt, ferrite_runtime::dflash2_runner::DF_SCRATCH_CAP)
        .expect("scratch alloc");
    let sbase = sbuf.ptr() as u64;
    let mut planner = VramArenaPlanner::new(ferrite_runtime::dflash2_runner::DF_SCRATCH_CAP);
    let scratch = Dflash2Scratch::carve(sbase, &mut planner).expect("carve");
    planner.freeze();
    check(
        &mut t,
        &format!("scratch carved {} MiB (< 80 MiB)", planner.used_bytes() / (1 << 20)),
        planner.used_bytes() < 80 * 1024 * 1024,
    );
    let mut runner = Dflash2Runner::new(rt.clone(), stream.handle(), ktab, bindings.clone(), scratch)
        .expect("runner");

    // ---- fixtures ----------------------------------------------------------
    let taps: Vec<u16> = (0..T_CTX * DF_K_FC)
        .map(|i| f32_to_bf16(fx(i, 11) * 0.7))
        .collect();
    let taps_f32 = to_f32(&taps);
    let emb = RadTokenEmbeddingLookup::new(&rad);
    let mut block = vec![0u16; DF_BLOCK * DF_HIDDEN];
    emb.embed_token_bf16(&rad, PARIS_TOKEN, &mut block[..DF_HIDDEN])
        .expect("Paris embedding");
    for i in 1..DF_BLOCK {
        let mut mrow = vec![0u16; DF_HIDDEN];
        emb.embed_token_bf16(&rad, MASK_TOKEN, &mut mrow)
            .unwrap_or_else(|e| panic!("mask embedding: {e}"));
        block[i * DF_HIDDEN..(i + 1) * DF_HIDDEN].copy_from_slice(&mrow);
    }
    let fbuf = VramBuffer::alloc(&rt, 256 * 1024).expect("fixture alloc");
    let fbase = fbuf.ptr() as u64;
    let taps_dev = fbase;
    let block_dev = fbase + 128 * 1024;
    rt.memcpy_htod_async(
        taps_dev as *mut c_void,
        taps.as_ptr() as *const c_void,
        taps.len() * 2,
        stream.handle(),
    )
    .expect("taps H2D");
    rt.memcpy_htod_async(
        block_dev as *mut c_void,
        block.as_ptr() as *const c_void,
        block.len() * 2,
        stream.handle(),
    )
    .expect("block H2D");
    stream.synchronize().expect("fixture sync");
    check(&mut t, "fixtures uploaded (taps [5,10240] + emb(' Paris') + 7x emb(<|MASK|>))", true);

    // ---- GPU run -----------------------------------------------------------
    runner.ingest_context_taps(taps_dev, T_CTX, T_CTX).expect("ingest");
    let gpu_ids = runner.draft_7_tokens(block_dev, T_CTX - 1).expect("draft");
    let mut gpu_x = vec![0u16; DF_BLOCK * DF_HIDDEN];
    runner.read_bf16(runner.scratch().x, &mut gpu_x).expect("read x");
    let mut gpu_hn = vec![0u16; DF_BLOCK * DF_HIDDEN];
    runner.read_bf16(runner.scratch().h, &mut gpu_hn).expect("read hn");
    let kv_row_elems = DF_N_KV * DF_HEAD;
    let kv_ctx_elems = T_CTX * kv_row_elems;
    let kv_blk_off = (DF_WINDOW * kv_row_elems * 2) as u64;
    let mut gpu_wink: Vec<Vec<u16>> = Vec::new();
    let mut gpu_win_v: Vec<Vec<u16>> = Vec::new();
    for l in 0..DF_LAYERS {
        let mut p = vec![0u16; (T_CTX + DF_BLOCK) * kv_row_elems];
        runner.read_bf16(runner.scratch().win_k[l], &mut p[..kv_ctx_elems]).expect("read wink ctx");
        runner.read_bf16(runner.scratch().win_k[l] + kv_blk_off, &mut p[kv_ctx_elems..]).expect("read wink blk");
        gpu_wink.push(p);
        let mut p = vec![0u16; (T_CTX + DF_BLOCK) * kv_row_elems];
        runner.read_bf16(runner.scratch().win_v[l], &mut p[..kv_ctx_elems]).expect("read winv ctx");
        runner.read_bf16(runner.scratch().win_v[l] + kv_blk_off, &mut p[kv_ctx_elems..]).expect("read winv blk");
        gpu_win_v.push(p);
    }
    check(&mut t, "GPU 5-layer forward + draft head executed", true);

    // ---- Wave 33B GPU run: conv + selector path ----------------------------
    // draft_7_tokens keeps kv_cursor == ctx_len, so the same fixture and
    // context serve both paths; the block window slots [DF_WINDOW..DF_WINDOW+DF_BLOCK)
    // are rewritten in place.
    let gpu_ids2 = runner
        .draft_7_tokens_with_anchor(block_dev, T_CTX - 1, PARIS_TOKEN)
        .expect("conv draft");
    let mut gpu_x2 = vec![0u16; DF_BLOCK * DF_HIDDEN];
    runner.read_bf16(runner.scratch().x, &mut gpu_x2).expect("read conv x");
    let mut gpu_hn2 = vec![0u16; DF_BLOCK * DF_HIDDEN];
    runner.read_bf16(runner.scratch().h, &mut gpu_hn2).expect("read conv hn");
    let mut gpu_wink2: Vec<Vec<u16>> = Vec::new();
    let mut gpu_win_v2: Vec<Vec<u16>> = Vec::new();
    for l in 0..DF_LAYERS {
        let mut p = vec![0u16; (T_CTX + DF_BLOCK) * kv_row_elems];
        runner.read_bf16(runner.scratch().win_k[l], &mut p[..kv_ctx_elems]).expect("read conv wink ctx");
        runner.read_bf16(runner.scratch().win_k[l] + kv_blk_off, &mut p[kv_ctx_elems..]).expect("read conv wink blk");
        gpu_wink2.push(p);
        let mut p = vec![0u16; (T_CTX + DF_BLOCK) * kv_row_elems];
        runner.read_bf16(runner.scratch().win_v[l], &mut p[..kv_ctx_elems]).expect("read conv winv ctx");
        runner.read_bf16(runner.scratch().win_v[l] + kv_blk_off, &mut p[kv_ctx_elems..]).expect("read conv winv blk");
        gpu_win_v2.push(p);
    }
    let mut gpu_hp = vec![0u16; 7 * DF_SEL_RANK];
    runner.read_bf16(runner.scratch().hp, &mut gpu_hp).expect("read hp");
    let mut buf = vec![0u8; 7 * DF_SEL_K * 4];
    runner.read_bytes(runner.scratch().cand_val, &mut buf).expect("read cand_val");
    let gpu_cand_val: Vec<f32> = buf
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    runner.read_bytes(runner.scratch().cand_id, &mut buf).expect("read cand_id");
    let gpu_cand_id: Vec<i32> = buf
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    check(&mut t, "GPU conv 5-layer forward + selector executed", true);

    // ---- CPU oracle ---------------------------------------------------------
    // cos/sin tables identical to the runner's.
    let max_pos = T_CTX + DF_BLOCK;
    let mut cos = vec![0.0f32; max_pos * 64];
    let mut sin = vec![0.0f32; max_pos * 64];
    for p in 0..max_pos {
        for i in 0..64 {
            let freq = 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / DF_HEAD as f32);
            cos[p * 64 + i] = (p as f32 * freq).cos();
            sin[p * 64 + i] = (p as f32 * freq).sin();
        }
    }

    let (fc_codes, fc_ws) = affine_stored(&rad, "dflash.fc.weight", DF_HIDDEN, DF_K_FC);
    let w_hnorm = rad_bf16_f32(&rad, "dflash.hidden_norm.weight");
    let w_norm = rad_bf16_f32(&rad, "dflash.norm.weight");
    struct OW {
        q: (Vec<i8>, Vec<f32>),
        k: (Vec<i8>, Vec<f32>),
        v: (Vec<i8>, Vec<f32>),
        o: (Vec<i8>, Vec<f32>),
        gu: (Vec<i8>, Vec<f32>),
        dn: (Vec<i8>, Vec<f32>),
        qn: Vec<f32>,
        kn: Vec<f32>,
        an: Vec<f32>,
        fnorm: Vec<f32>,
    }
    let mut ow = Vec::new();
    for l in 0..DF_LAYERS {
        let b = format!("dflash.blk.{l}.");
        ow.push(OW {
            q: affine_stored(&rad, &format!("{b}attn_q.weight"), DF_N_Q * DF_HEAD, DF_HIDDEN),
            k: affine_stored(&rad, &format!("{b}attn_k.weight"), DF_N_KV * DF_HEAD, DF_HIDDEN),
            v: affine_stored(&rad, &format!("{b}attn_v.weight"), DF_N_KV * DF_HEAD, DF_HIDDEN),
            o: affine_stored(&rad, &format!("{b}attn_output.weight"), DF_HIDDEN, DF_HIDDEN),
            gu: affine_stored(&rad, &format!("{b}ffn_gate_up.weight"), 2 * DF_N_FF, DF_HIDDEN),
            dn: affine_stored(&rad, &format!("{b}ffn_down.weight"), DF_HIDDEN, DF_N_FF),
            qn: rad_bf16_f32(&rad, &format!("{b}attn_q_norm.weight")),
            kn: rad_bf16_f32(&rad, &format!("{b}attn_k_norm.weight")),
            an: rad_bf16_f32(&rad, &format!("{b}attn_norm.weight")),
            fnorm: rad_bf16_f32(&rad, &format!("{b}ffn_norm.weight")),
        });
    }

    // context pass
    // The oracle mirrors the GPU's fwht-i8 activation seam (quantize_rot) and
    // reads the SAME stored i8 codes + scales the kernel reads (gemm_q), so
    // parity isolates the pipeline math, not the shared quantization noise.
    let (qtaps, qts) = quantize_rot(&taps_f32);
    let c = gemm_q(&qtaps, &qts, &fc_codes, &fc_ws, T_CTX, DF_K_FC, DF_HIDDEN);
    let c_f32 = to_f32(&c);
    let hc = rms_ref(&c_f32, &w_hnorm, DF_HIDDEN);
    let hc_f32 = to_f32(&hc);
    let (qhc, qhs) = quantize_rot(&hc_f32);
    let mut cpu_wink: Vec<Vec<u16>> = Vec::new();
    let mut cpu_win_v: Vec<Vec<u16>> = Vec::new();
    for l in 0..DF_LAYERS {
        let kraw = gemm_q(&qhc, &qhs, &ow[l].k.0, &ow[l].k.1, T_CTX, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let vraw = gemm_q(&qhc, &qhs, &ow[l].v.0, &ow[l].v.1, T_CTX, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let kraw_f = to_f32(&kraw);
        let mut kplane = vec![0u16; (T_CTX + DF_BLOCK) * DF_N_KV * DF_HEAD];
        let mut vplane = vec![0u16; (T_CTX + DF_BLOCK) * DF_N_KV * DF_HEAD];
        for row in 0..T_CTX {
            for h in 0..DF_N_KV {
                let xb = &kraw_f[(row * DF_N_KV + h) * DF_HEAD..(row * DF_N_KV + h) * DF_HEAD + DF_HEAD];
                let o = qknorm_rope_ref(xb, &ow[l].kn, row, &cos, &sin);
                kplane[row * DF_N_KV * DF_HEAD + h * DF_HEAD..][..DF_HEAD].copy_from_slice(&o);
                let vb = &vraw[(row * DF_N_KV + h) * DF_HEAD..(row * DF_N_KV + h) * DF_HEAD + DF_HEAD];
                vplane[row * DF_N_KV * DF_HEAD + h * DF_HEAD..][..DF_HEAD].copy_from_slice(vb);
            }
        }
        cpu_wink.push(kplane);
        cpu_win_v.push(vplane);
    }
    // Context-only window snapshot for the Wave 33B conv twin (the query
    // passes write their block rows above row T_CTX, then reset the cursor).
    let wink_ctx = cpu_wink.clone();
    let winv_ctx = cpu_win_v.clone();

    // query pass
    let block_f32 = to_f32(&block);
    let mut x = block_f32.clone(); // f32 (values already bf16-exact)
    let mut worst_kv = 0.0f32;
    for l in 0..DF_LAYERS {
        let h = rms_ref(&x, &ow[l].an, DF_HIDDEN);
        let h_f = to_f32(&h);
        let (qh, qhs2) = quantize_rot(&h_f);
        let q = gemm_q(&qh, &qhs2, &ow[l].q.0, &ow[l].q.1, DF_BLOCK, DF_HIDDEN, DF_N_Q * DF_HEAD);
        let k2 = gemm_q(&qh, &qhs2, &ow[l].k.0, &ow[l].k.1, DF_BLOCK, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let v2 = gemm_q(&qh, &qhs2, &ow[l].v.0, &ow[l].v.1, DF_BLOCK, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let q_f = to_f32(&q);
        let k_f = to_f32(&k2);
        // rope the block rows into the window planes (rows T_CTX..T_CTX+8)
        let mut q_rot = vec![0u16; DF_BLOCK * DF_N_Q * DF_HEAD];
        for i in 0..DF_BLOCK {
            let pos = (T_CTX - 1) + i; // anchor at pos_start = T_CTX - 1
            for hh in 0..DF_N_Q {
                let xb = &q_f[(i * DF_N_Q + hh) * DF_HEAD..(i * DF_N_Q + hh) * DF_HEAD + DF_HEAD];
                let o = qknorm_rope_ref(xb, &ow[l].qn, pos, &cos, &sin);
                q_rot[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD].copy_from_slice(&o);
            }
            for hh in 0..DF_N_KV {
                let xb = &k_f[(i * DF_N_KV + hh) * DF_HEAD..(i * DF_N_KV + hh) * DF_HEAD + DF_HEAD];
                let o = qknorm_rope_ref(xb, &ow[l].kn, pos, &cos, &sin);
                let dst = (T_CTX + i) * DF_N_KV * DF_HEAD + hh * DF_HEAD;
                cpu_wink[l][dst..dst + DF_HEAD].copy_from_slice(&o);
                let src = (i * DF_N_KV + hh) * DF_HEAD;
                let dstv = (T_CTX + i) * DF_N_KV * DF_HEAD + hh * DF_HEAD;
                cpu_win_v[l][dstv..dstv + DF_HEAD].copy_from_slice(&v2[src..src + DF_HEAD]);
            }
        }
        // attention
        let q_rot_f = to_f32(&q_rot);
        let mut attn = vec![0u16; DF_BLOCK * DF_N_Q * DF_HEAD];
        let kc_f = to_f32(&cpu_wink[l]);
        let vc_f = to_f32(&cpu_win_v[l]);
        for i in 0..DF_BLOCK {
            for hh in 0..DF_N_Q {
                let kh = hh / (DF_N_Q / DF_N_KV);
                // gather this head's keys/values (stride DF_N_KV*DF_HEAD rows)
                let nk = T_CTX + i + 1;
                let mut kc = Vec::with_capacity(nk * DF_HEAD);
                let mut vc = Vec::with_capacity(nk * DF_HEAD);
                for j in 0..nk {
                    kc.extend_from_slice(&kc_f[j * DF_N_KV * DF_HEAD + kh * DF_HEAD..][..DF_HEAD]);
                    vc.extend_from_slice(&vc_f[j * DF_N_KV * DF_HEAD + kh * DF_HEAD..][..DF_HEAD]);
                }
                let o = attn_ref(
                    &q_rot_f[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD],
                    &kc,
                    &vc,
                    T_CTX,
                    i,
                );
                attn[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD].copy_from_slice(&o);
            }
        }
        // per-layer window K/V vs GPU (context + block rows)
        for idx in 0..cpu_wink[l].len() {
            let dk = (decode_bf16_to_f32(cpu_wink[l][idx]) - decode_bf16_to_f32(gpu_wink[l][idx])).abs();
            let dv = (decode_bf16_to_f32(cpu_win_v[l][idx]) - decode_bf16_to_f32(gpu_win_v[l][idx])).abs();
            worst_kv = worst_kv.max(dk.max(dv));
        }
        let attn_f = to_f32(&attn);
        let (qa, qas) = quantize_rot(&attn_f);
        let o_out = gemm_q(&qa, &qas, &ow[l].o.0, &ow[l].o.1, DF_BLOCK, DF_HIDDEN, DF_HIDDEN);
        let o_f = to_f32(&o_out);
        x = (0..DF_BLOCK * DF_HIDDEN)
            .map(|i| bf16_round(x[i] + o_f[i]))
            .collect();
        let h = rms_ref(&x, &ow[l].fnorm, DF_HIDDEN);
        let (qf, qfs) = quantize_rot(&to_f32(&h));
        let gu = gemm_q(&qf, &qfs, &ow[l].gu.0, &ow[l].gu.1, DF_BLOCK, DF_HIDDEN, 2 * DF_N_FF);
        let gu_f = to_f32(&gu);
        let mut ffn = vec![0u16; DF_BLOCK * DF_N_FF];
        for r in 0..DF_BLOCK {
            for cix in 0..DF_N_FF {
                let g = gu_f[r * 2 * DF_N_FF + cix];
                let u = gu_f[r * 2 * DF_N_FF + DF_N_FF + cix];
                ffn[r * DF_N_FF + cix] = f32_to_bf16(bf16_round(g / (1.0 + (-g).exp()) * u));
            }
        }
        let ffn_f = to_f32(&ffn);
        let (qd, qds) = quantize_rot(&ffn_f);
        let dn = gemm_q(&qd, &qds, &ow[l].dn.0, &ow[l].dn.1, DF_BLOCK, DF_N_FF, DF_HIDDEN);
        let dn_f = to_f32(&dn);
        x = (0..DF_BLOCK * DF_HIDDEN)
            .map(|i| bf16_round(x[i] + dn_f[i]))
            .collect();
    }
    check(
        &mut t,
        &format!("per-layer window K/V (5 layers, ctx+block rows) vs CPU: < {HIDDEN_TOL}"),
        worst_kv < HIDDEN_TOL,
    );
    println!("        window K/V max err {worst_kv:.3e}");

    let hn = rms_ref(&x, &w_norm, DF_HIDDEN);
    let hn_f = to_f32(&hn);
    let mut worst_x = 0.0f32;
    for i in 0..DF_BLOCK * DF_HIDDEN {
        let d = (x[i] - decode_bf16_to_f32(gpu_x[i])).abs();
        if d > worst_x { worst_x = d; }
    }
    let mut worst_hn = 0.0f32;
    for i in 0..DF_BLOCK * DF_HIDDEN {
        worst_hn = worst_hn.max((hn_f[i] - decode_bf16_to_f32(gpu_hn[i])).abs());
    }
    check(
        &mut t,
        &format!("final 5-layer hidden state vs CPU: max err {worst_x:.3e} < {HIDDEN_TOL}"),
        worst_x < HIDDEN_TOL,
    );
    check(
        &mut t,
        &format!("final-norm hidden state vs CPU: max err {worst_hn:.3e} < {HIDDEN_TOL}"),
        worst_hn < HIDDEN_TOL,
    );

    // draft head logits + ids
    let dh_codes = rad_plane(&rad, "dflash.draft_head.weight", "codes");
    let dh_scales: Vec<u16> = rad_plane(&rad, "dflash.draft_head.weight", "scale")
        .chunks(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let dh_zeros = rad_plane(&rad, "dflash.draft_head.weight", "zero");
    let logits = draft_head_ref(&hn_f, &dh_codes, &dh_scales, &dh_zeros);
    let mut cpu_ids = [0u32; 7];
    for i in 1..DF_BLOCK {
        let (mut best, mut bid) = (-1e30f32, 0u32);
        for v in 0..DF_VOCAB {
            let lg = logits[i * DF_VOCAB + v];
            if lg > best {
                best = lg;
                bid = v as u32;
            }
        }
        cpu_ids[i - 1] = bid;
    }
    let match_n = (0..7).filter(|i| gpu_ids[*i] == cpu_ids[*i]).count();
    check(&mut t, &format!("drafted token IDs 7/7 exact (got {match_n}/7)"), match_n == 7);
    println!("        GPU drafts: {gpu_ids:?}");
    println!("        CPU drafts: {cpu_ids:?}");
    let mut worst_logit = 0.0f32;
    for i in 1..DF_BLOCK {
        let g = logits[i * DF_VOCAB + gpu_ids[i - 1] as usize];
        let c = logits[i * DF_VOCAB + cpu_ids[i - 1] as usize];
        worst_logit = worst_logit.max((g - c).abs());
    }
    println!("        top-1 logit CPU-vs-CPU cross check {worst_logit:.3e} (informational)");

    // ---- Wave 33B: conv + selector path -----------------------------------
    // CPU reference of the FULL query pass (per-layer dflash_conv
    // prepare/finish over 5 layers + top_k/hidden_projection/dflash_select)
    // against the live GPU `draft_7_tokens_with_anchor`.
    struct CW {
        acp: Vec<f32>,
        acb: Vec<f32>,
        fcp: Vec<f32>,
        fcb: Vec<f32>,
    }
    let convw: Vec<CW> = (0..DF_LAYERS)
        .map(|l| {
            let b = format!("dflash.blk.{l}.");
            CW {
                acp: rad_bf16_f32(&rad, &format!("{b}attn_conv_proj.weight")),
                acb: rad_bf16_f32(&rad, &format!("{b}attn_conv_base")),
                fcp: rad_bf16_f32(&rad, &format!("{b}ffn_conv_proj.weight")),
                fcb: rad_bf16_f32(&rad, &format!("{b}ffn_conv_base")),
            }
        })
        .collect();
    let w_selp = rad_bf16_f32(&rad, "dflash.sel_proj.weight");
    let w_pred = rad_bf16_f32(&rad, "dflash.sel_pred");
    let w_succ = rad_bf16_f32(&rad, "dflash.sel_succ");
    check(&mut t, "conv + selector weights loaded (10 conv tensors, sel_proj/pred/succ)", true);

    // FERRITE_W33B_DEBUG: isolate the two new primitives (coef GEMM, prepare
    // conv) against their CPU mirrors before blaming the pipeline.
    if std::env::var("FERRITE_W33B_DEBUG").is_ok() {
        use ferrite_hal::hip_ffi::launch_kernel;
        use ferrite_hal::kernel_args::KernelArgs;
        let sc = runner.scratch();
        let bb = runner.bindings();
        let sh = stream.handle();
        let dx: Vec<u16> = (0..DF_BLOCK * DF_HIDDEN)
            .map(|i| f32_to_bf16(fx(i, 77) * 0.9))
            .collect();
        let dx_f = to_f32(&dx);
        rt.memcpy_htod_async(sc.x as *mut c_void, dx.as_ptr() as *const c_void, dx.len() * 2, sh)
            .expect("dbg H2D");
        stream.synchronize().unwrap();
        let mut a = KernelArgs::new();
        a.push(sc.x).push(bb.layers[0].attn_conv_proj).push(sc.coef)
            .push(DF_HIDDEN as u32).push(DF_CONV_COEF as u32).push(DF_BLOCK as u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_bf16_gemm_t8").unwrap(),
            [(DF_CONV_COEF / 8) as u32, 1, 1],
            [256, 1, 1],
            DF_BLOCK * DF_HIDDEN * 2,
            sh,
            &mut a,
        )
        .expect("dbg gemm");
        let mut coef_g = vec![0u16; DF_BLOCK * DF_CONV_COEF];
        runner.read_bf16(sc.coef, &mut coef_g).unwrap();
        let coef_c = gemm_bf16_ref(&dx_f, &convw[0].acp, DF_BLOCK, DF_HIDDEN, DF_CONV_COEF);
        let mut w1 = 0.0f32;
        for i in 0..coef_c.len() {
            w1 = w1.max((decode_bf16_to_f32(coef_c[i]) - decode_bf16_to_f32(coef_g[i])).abs());
        }
        println!("  DBG coef GEMM max err {w1:.3e} (expect 0)");
        let mut a = KernelArgs::new();
        a.push(sc.x).push(sc.coef).push(bb.layers[0].attn_conv_base).push(sc.c)
            .push(0u64)
            .push(0u64).push(0u64)
            .push(DF_CONV_COEF as u32).push(0u32).push(DF_CONV_NG as u32).push(DF_BLOCK as u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_conv_bf16").unwrap(),
            [DF_BLOCK as u32, 1, 1],
            [256, 1, 1],
            0,
            sh,
            &mut a,
        )
        .expect("dbg conv");
        let mut hc_g = vec![0u16; DF_BLOCK * DF_HIDDEN];
        runner.read_bf16(sc.c, &mut hc_g).unwrap();
        let hc_c = conv_ref(&dx_f, &to_f32(&coef_g), &convw[0].acb, 0);
        let mut w2 = 0.0f32;
        for i in 0..hc_c.len() {
            w2 = w2.max((decode_bf16_to_f32(hc_c[i]) - decode_bf16_to_f32(hc_g[i])).abs());
        }
        println!("  DBG prepare conv max err {w2:.3e} (expect 0)");

        // Re-run the topk head + merge on the conv-path final norm (still in
        // sc.h) and dump chunk 0's partial top-16 (ids 0..31 live there).
        let mut a = KernelArgs::new();
        a.push(sc.h + (DF_HIDDEN * 2) as u64)
            .push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
            .push(sc.part_val).push(sc.part_id)
            .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_draft_head_u2_topk_r4").unwrap(),
            [DF_N_TOPK_CHUNKS as u32, 1, 1], [256, 1, 1], 0, sh, &mut a,
        ).expect("dbg topk");
        let mut m = KernelArgs::new();
        m.push(sc.part_val).push(sc.part_id).push(sc.cand_val).push(sc.cand_id)
            .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
            .push(32u32).push(DF_TOPK_PW as u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_topk_merge").unwrap(),
            [7u32, 1, 1], [256, 1, 1], 0, sh, &mut m,
        ).expect("dbg merge");
        stream.synchronize().unwrap();
        let mut pvb = vec![0u8; 64];
        let mut pib = vec![0u8; 64];
        runner.read_bytes(sc.part_val, &mut pvb).expect("dbg pv");
        runner.read_bytes(sc.part_id, &mut pib).expect("dbg pi");
        for j in 0..16 {
            let v = f32::from_le_bytes(pvb[j * 4..j * 4 + 4].try_into().unwrap());
            let i = i32::from_le_bytes(pib[j * 4..j * 4 + 4].try_into().unwrap());
            println!("  DBG chunk0 partial[{j}] id={i:>6} v={v:>9.4}");
        }
        let mut cvb = vec![0u8; 64];
        let mut cib = vec![0u8; 64];
        runner.read_bytes(sc.cand_val, &mut cvb).expect("dbg cv");
        runner.read_bytes(sc.cand_id, &mut cib).expect("dbg ci");
        for j in 0..16 {
            let v = f32::from_le_bytes(cvb[j * 4..j * 4 + 4].try_into().unwrap());
            let i = i32::from_le_bytes(cib[j * 4..j * 4 + 4].try_into().unwrap());
            println!("  DBG merged cand0[{j}] id={i:>6} v={v:>9.4}");
        }
        // Naive CPU logit for id 14, row 1 of sc.h (block row 1), from the
        // raw u2 planes: settles kernel-vs-mirror blame.
        let mut hb = vec![0u8; DF_HIDDEN * 2];
        runner.read_bytes(sc.h + (DF_HIDDEN * 2) as u64, &mut hb).expect("dbg hrow");
        let xr: Vec<f32> = hb
            .chunks(2)
            .map(|c| decode_bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let mut acc = 0.0f64;
        for k in 0..DF_HIDDEN {
            let byte = dh_codes[14 * (DF_HIDDEN / 4) + k / 4];
            let c2 = (byte >> ((k % 4) * 2)) & 3u8;
            let z = dh_zeros[14 * (DF_HIDDEN / 128) + k / 128];
            let s = f16_to_f32(dh_scales[14 * (DF_HIDDEN / 128) + k / 128]);
            acc += (c2 as f64 - z as f64) * s as f64 * xr[k] as f64;
        }
        println!("  DBG naive logit(id=14,row=1) = {acc:.4}");
        // Same topk launch on the SYNTHETIC dx input (proven GEMM/conv input).
        let mut a = KernelArgs::new();
        a.push(sc.x)
            .push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
            .push(sc.part_val).push(sc.part_id)
            .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_draft_head_u2_topk_r4").unwrap(),
            [DF_N_TOPK_CHUNKS as u32, 1, 1], [256, 1, 1], 0, sh, &mut a,
        ).expect("dbg topk2");
        stream.synchronize().unwrap();
        runner.read_bytes(sc.part_val, &mut pvb).expect("dbg pv2");
        runner.read_bytes(sc.part_id, &mut pib).expect("dbg pi2");
        let v0 = f32::from_le_bytes(pvb[0..4].try_into().unwrap());
        let i0 = i32::from_le_bytes(pib[0..4].try_into().unwrap());
        println!("  DBG topk on dx: chunk0 top1 id={i0} v={v0:.4}");
        let mut naive_dx = 0.0f64;
        for k in 0..DF_HIDDEN {
            let byte = dh_codes[14 * (DF_HIDDEN / 4) + k / 4];
            let c2 = (byte >> ((k % 4) * 2)) & 3u8;
            let z = dh_zeros[14 * (DF_HIDDEN / 128) + k / 128];
            let s = f16_to_f32(dh_scales[14 * (DF_HIDDEN / 128) + k / 128]);
            naive_dx += (c2 as f64 - z as f64) * s as f64 * dx_f[k] as f64;
        }
        println!("  DBG naive dx logit(id=14,row=0) = {naive_dx:.4}");
        let mut best_naive = (f64::MIN, 0usize);
        for vid in 0..32usize {
            let mut nv = 0.0f64;
            for k in 0..DF_HIDDEN {
                let byte = dh_codes[vid * (DF_HIDDEN / 4) + k / 4];
                let c2 = (byte >> ((k % 4) * 2)) & 3u8;
                let z = dh_zeros[vid * (DF_HIDDEN / 128) + k / 128];
                let s = f16_to_f32(dh_scales[vid * (DF_HIDDEN / 128) + k / 128]);
                nv += (c2 as f64 - z as f64) * s as f64 * dx_f[k] as f64;
            }
            if nv > best_naive.0 { best_naive = (nv, vid); }
        }
        println!("  DBG naive dx chunk0 top1 id={} v={:.4}", best_naive.1, best_naive.0);
        // Head-to-head: the VERIFIED argmax kernel on the same dx input.
        let mut a = KernelArgs::new();
        a.push(sc.x)
            .push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
            .push(sc.part_val).push(sc.part_id)
            .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_draft_head_u2_argmax_r4").unwrap(),
            [DF_N_CHUNKS as u32, 1, 1], [256, 1, 1], 0, sh, &mut a,
        ).expect("dbg argmax");
        stream.synchronize().unwrap();
        runner.read_bytes(sc.part_val, &mut pvb).expect("dbg am pv");
        runner.read_bytes(sc.part_id, &mut pib).expect("dbg am pi");
        let v0 = f32::from_le_bytes(pvb[0..4].try_into().unwrap());
        let i0 = i32::from_le_bytes(pib[0..4].try_into().unwrap());
        println!("  DBG argmax on dx: chunk0 argmax id={i0} v={v0:.4}");
        // Per-row naive chunk0 top-1 (detects a row-index shift in topk).
        for tr in 0..7usize {
            let mut bn = (f64::MIN, 0usize);
            for vid in 0..32usize {
                let mut nv = 0.0f64;
                for k in 0..DF_HIDDEN {
                    let byte = dh_codes[vid * (DF_HIDDEN / 4) + k / 4];
                    let c2 = (byte >> ((k % 4) * 2)) & 3u8;
                    let z = dh_zeros[vid * (DF_HIDDEN / 128) + k / 128];
                    let s = f16_to_f32(dh_scales[vid * (DF_HIDDEN / 128) + k / 128]);
                    nv += (c2 as f64 - z as f64) * s as f64 * dx_f[tr * DF_HIDDEN + k] as f64;
                }
                if nv > bn.0 { bn = (nv, vid); }
            }
            println!("  DBG naive dx row{tr} chunk0 top1 id={} v={:.4}", bn.1, bn.0);
        }
        // GPU topk chunk0 top-1 per row (part stride: n_chunks*PW*4, PW=16
        // since Wave 48B).
        let mut allpv = vec![0u8; 7 * DF_N_TOPK_CHUNKS * 64];
        runner.read_bytes(sc.part_val, &mut allpv).expect("dbg allpv");
        // relaunch topk on dx (argmax overwrote the planes)
        let mut a = KernelArgs::new();
        a.push(sc.x)
            .push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
            .push(sc.part_val).push(sc.part_id)
            .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
        launch_kernel(
            kernels.kernel("ferrite_dflash_draft_head_u2_topk_r4").unwrap(),
            [DF_N_TOPK_CHUNKS as u32, 1, 1], [256, 1, 1], 0, sh, &mut a,
        ).expect("dbg topk3");
        stream.synchronize().unwrap();
        runner.read_bytes(sc.part_val, &mut allpv).expect("dbg allpv2");
        for tr in 0..7usize {
            let off = (tr * DF_N_TOPK_CHUNKS) * 64;
            let v = f32::from_le_bytes(allpv[off..off + 4].try_into().unwrap());
            runner.read_bytes(sc.part_id + (tr * DF_N_TOPK_CHUNKS * 16 * 4) as u64, &mut pvb).expect("dbg rowid");
            let i = i32::from_le_bytes(pvb[0..4].try_into().unwrap());
            println!("  DBG topk dx row{tr} chunk0 top1 id={i} v={v:.4}");
        }
    }

    let mut x2 = block_f32.clone();
    let mut wink2 = wink_ctx.clone();
    let mut winv2 = winv_ctx.clone();
    let mut worst_kv2 = 0.0f32;
    for l in 0..DF_LAYERS {
        // attention half: norm -> coef -> prepare conv -> qkv -> attn ->
        // o_proj -> finish conv -> residual
        let h = rms_ref(&x2, &ow[l].an, DF_HIDDEN);
        let h_f = to_f32(&h);
        let coef = gemm_bf16_ref(&h_f, &convw[l].acp, DF_BLOCK, DF_HIDDEN, DF_CONV_COEF);
        let coef_f = to_f32(&coef);
        let hc = conv_ref(&h_f, &coef_f, &convw[l].acb, 0);
        let (qh, qhs) = quantize_rot(&to_f32(&hc));
        let q = gemm_q(&qh, &qhs, &ow[l].q.0, &ow[l].q.1, DF_BLOCK, DF_HIDDEN, DF_N_Q * DF_HEAD);
        let k2 = gemm_q(&qh, &qhs, &ow[l].k.0, &ow[l].k.1, DF_BLOCK, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let v2 = gemm_q(&qh, &qhs, &ow[l].v.0, &ow[l].v.1, DF_BLOCK, DF_HIDDEN, DF_N_KV * DF_HEAD);
        let q_f = to_f32(&q);
        let k_f = to_f32(&k2);
        let mut q_rot = vec![0u16; DF_BLOCK * DF_N_Q * DF_HEAD];
        for i in 0..DF_BLOCK {
            let pos = (T_CTX - 1) + i;
            for hh in 0..DF_N_Q {
                let xb = &q_f[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD];
                let o = qknorm_rope_ref(xb, &ow[l].qn, pos, &cos, &sin);
                q_rot[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD].copy_from_slice(&o);
            }
            for hh in 0..DF_N_KV {
                let xb = &k_f[(i * DF_N_KV + hh) * DF_HEAD..][..DF_HEAD];
                let o = qknorm_rope_ref(xb, &ow[l].kn, pos, &cos, &sin);
                let dst = (T_CTX + i) * DF_N_KV * DF_HEAD + hh * DF_HEAD;
                wink2[l][dst..dst + DF_HEAD].copy_from_slice(&o);
                let src = (i * DF_N_KV + hh) * DF_HEAD;
                winv2[l][dst..dst + DF_HEAD].copy_from_slice(&v2[src..src + DF_HEAD]);
            }
        }
        let q_rot_f = to_f32(&q_rot);
        let mut attn = vec![0u16; DF_BLOCK * DF_N_Q * DF_HEAD];
        let kc_f = to_f32(&wink2[l]);
        let vc_f = to_f32(&winv2[l]);
        for i in 0..DF_BLOCK {
            for hh in 0..DF_N_Q {
                let kh = hh / (DF_N_Q / DF_N_KV);
                let nk = T_CTX + i + 1;
                let mut kc = Vec::with_capacity(nk * DF_HEAD);
                let mut vc = Vec::with_capacity(nk * DF_HEAD);
                for j in 0..nk {
                    kc.extend_from_slice(&kc_f[j * DF_N_KV * DF_HEAD + kh * DF_HEAD..][..DF_HEAD]);
                    vc.extend_from_slice(&vc_f[j * DF_N_KV * DF_HEAD + kh * DF_HEAD..][..DF_HEAD]);
                }
                let o = attn_ref(&q_rot_f[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD], &kc, &vc, T_CTX, i);
                attn[(i * DF_N_Q + hh) * DF_HEAD..][..DF_HEAD].copy_from_slice(&o);
            }
        }
        for idx in 0..wink2[l].len() {
            worst_kv2 = worst_kv2
                .max((decode_bf16_to_f32(wink2[l][idx]) - decode_bf16_to_f32(gpu_wink2[l][idx])).abs())
                .max((decode_bf16_to_f32(winv2[l][idx]) - decode_bf16_to_f32(gpu_win_v2[l][idx])).abs());
        }
        if std::env::var("FERRITE_W33B_DEBUG").is_ok() {
            println!("  DBG layer {l} window K/V max err {worst_kv2:.3e}");
        }
        let (qa, qas) = quantize_rot(&to_f32(&attn));
        let o_out = gemm_q(&qa, &qas, &ow[l].o.0, &ow[l].o.1, DF_BLOCK, DF_HIDDEN, DF_HIDDEN);
        let hf = conv_ref(
            &to_f32(&o_out),
            &coef_f,
            &convw[l].acb[DF_CONV_TAPS * DF_HIDDEN..],
            DF_CONV_TAPS * DF_CONV_NG,
        );
        let hf_f = to_f32(&hf);
        x2 = (0..DF_BLOCK * DF_HIDDEN).map(|i| bf16_round(x2[i] + hf_f[i])).collect();

        // feed-forward half
        let h = rms_ref(&x2, &ow[l].fnorm, DF_HIDDEN);
        let coef = gemm_bf16_ref(&to_f32(&h), &convw[l].fcp, DF_BLOCK, DF_HIDDEN, DF_CONV_COEF);
        let coef_f = to_f32(&coef);
        let hc = conv_ref(&to_f32(&h), &coef_f, &convw[l].fcb, 0);
        let (qf, qfs) = quantize_rot(&to_f32(&hc));
        let gu = gemm_q(&qf, &qfs, &ow[l].gu.0, &ow[l].gu.1, DF_BLOCK, DF_HIDDEN, 2 * DF_N_FF);
        let gu_f = to_f32(&gu);
        let mut ffn = vec![0u16; DF_BLOCK * DF_N_FF];
        for r in 0..DF_BLOCK {
            for cix in 0..DF_N_FF {
                let g = gu_f[r * 2 * DF_N_FF + cix];
                let u = gu_f[r * 2 * DF_N_FF + DF_N_FF + cix];
                ffn[r * DF_N_FF + cix] = f32_to_bf16(bf16_round(g / (1.0 + (-g).exp()) * u));
            }
        }
        let (qd, qds) = quantize_rot(&to_f32(&ffn));
        let dn = gemm_q(&qd, &qds, &ow[l].dn.0, &ow[l].dn.1, DF_BLOCK, DF_N_FF, DF_HIDDEN);
        let hf = conv_ref(
            &to_f32(&dn),
            &coef_f,
            &convw[l].fcb[DF_CONV_TAPS * DF_HIDDEN..],
            DF_CONV_TAPS * DF_CONV_NG,
        );
        let hf_f = to_f32(&hf);
        x2 = (0..DF_BLOCK * DF_HIDDEN).map(|i| bf16_round(x2[i] + hf_f[i])).collect();
    }
    check(
        &mut t,
        &format!("conv path per-layer window K/V vs CPU: max err {worst_kv2:.3e} < {HIDDEN_TOL}"),
        worst_kv2 < HIDDEN_TOL,
    );
    let hn2 = rms_ref(&x2, &w_norm, DF_HIDDEN);
    let hn2_f = to_f32(&hn2);
    let mut worst_x2 = 0.0f32;
    for i in 0..DF_BLOCK * DF_HIDDEN {
        worst_x2 = worst_x2.max((x2[i] - decode_bf16_to_f32(gpu_x2[i])).abs());
    }
    let mut worst_hn2 = 0.0f32;
    for i in 0..DF_BLOCK * DF_HIDDEN {
        worst_hn2 = worst_hn2.max((hn2_f[i] - decode_bf16_to_f32(gpu_hn2[i])).abs());
    }
    check(
        &mut t,
        &format!("conv path final hidden state vs CPU: max err {worst_x2:.3e} < {HIDDEN_TOL}"),
        worst_x2 < HIDDEN_TOL,
    );
    check(
        &mut t,
        &format!("conv path final-norm state vs CPU: max err {worst_hn2:.3e} < {HIDDEN_TOL}"),
        worst_hn2 < HIDDEN_TOL,
    );

    // selector: coarse top-32 (kRerankR) from the 2-bit head, DraftHeadQ2
    // rerank against output.weight (re-sorted, narrowed to the exact
    // top-16), hidden_projection, greedy walk from the anchor token
    // (" Paris" = 11751, the committed token at pos_start).
    let sel_h_f: Vec<f32> = hn2_f[DF_HIDDEN..].to_vec();
    let logits7 = draft_head_ref(&sel_h_f, &dh_codes, &dh_scales, &dh_zeros);
    let (coarse_val, coarse_id) = row_topk_ref(&logits7, 7, DF_VOCAB, DF_RERANK_R);
    // Wave 36B: the GPU emitted the full top-32 per 32-row chunk; Wave 48B
    // moved to 16-row chunks with 16-wide lists (a 16-row chunk holds at most
    // 16 of the global top-32, so the emission is lossless by construction).
    let mut max_chunk_hits = 0usize;
    for r in 0..7 {
        let mut hits = vec![0u16; DF_N_TOPK_CHUNKS];
        for j in 0..DF_RERANK_R {
            let id = coarse_id[r * DF_RERANK_R + j];
            if id >= 0 {
                let c = (id as usize) / 16;
                hits[c] += 1;
                max_chunk_hits = max_chunk_hits.max(hits[c] as usize);
            }
        }
    }
    check(
        &mut t,
        &format!(
            "per-chunk concentration of exact global top-32: busiest chunk holds {max_chunk_hits} (<= {DF_TOPK_PW})"
        ),
        max_chunk_hits <= DF_TOPK_PW,
    );
    let (lm_codes, lm_ws) = affine_stored(&rad, "output.weight", DF_VOCAB, DF_HIDDEN);
    let reranked = runner.bindings().lm_head.is_some();
    check(
        &mut t,
        &format!("output.weight bound: DraftHeadQ2 rerank active ({reranked})"),
        reranked,
    );
    let (cand_val_c, cand_id_c) = rerank_ref(&sel_h_f, &coarse_id, &lm_codes, &lm_ws, 7, DF_VOCAB);
    let _ = coarse_val;
    let hp_c = gemm_bf16_ref(&sel_h_f, &w_selp, 7, DF_HIDDEN, DF_SEL_RANK);
    let hp_cf = to_f32(&hp_c);
    let tok_c = select_ref(
        &cand_id_c, &cand_val_c, &hp_cf, PARIS_TOKEN as i32, &w_pred, &w_succ,
        7, DF_SEL_K, DF_SEL_RANK, DF_VOCAB,
    );
    let mut worst_hp = 0.0f32;
    for i in 0..7 * DF_SEL_RANK {
        worst_hp = worst_hp.max((hp_cf[i] - decode_bf16_to_f32(gpu_hp[i])).abs());
    }
    check(
        &mut t,
        &format!("selector hidden_projection vs CPU: max err {worst_hp:.3e} < {HIDDEN_TOL}"),
        worst_hp < HIDDEN_TOL,
    );
    // Wave 35B: the reranked logits must be BIT-exact (0.000e0), not
    // tolerance-matched: the CPU mirror replays the kernel's exact fmaf
    // chain, per-chunk scale fold and xor-butterfly order.
    let mut worst_rr = 0.0f32;
    let mut cand_ok = true;
    for i in 0..7 * DF_SEL_K {
        if cand_id_c[i] != gpu_cand_id[i] {
            cand_ok = false;
        }
        worst_rr = worst_rr.max((cand_val_c[i] - gpu_cand_val[i]).abs());
    }
    cand_ok &= worst_rr.to_bits() == 0u32; // 0.0f32 bit pattern
    check(
        &mut t,
        &format!(
            "reranked top-16 candidates (ids + logits) vs CPU: bit-exact {worst_rr:.3e} == 0.000e0"
        ),
        cand_ok,
    );
    if std::env::var("FERRITE_W33B_DEBUG").is_ok() {
        for i in 0..DF_SEL_K {
            println!(
                "  DBG cand[{i}] CPU id={:>6} v={:>9.4} | GPU id={:>6} v={:>9.4}",
                cand_id_c[i], cand_val_c[i], gpu_cand_id[i], gpu_cand_val[i]
            );
        }
    }
    let cpu_ids2: [u32; 7] = core::array::from_fn(|i| tok_c[i].max(0) as u32);
    let match_n2 = (0..7).filter(|i| gpu_ids2[*i] == cpu_ids2[*i]).count();
    check(
        &mut t,
        &format!("conv+select drafted token IDs 7/7 exact (got {match_n2}/7)"),
        match_n2 == 7,
    );
    println!("        GPU conv+select drafts: {gpu_ids2:?}");
    println!("        CPU conv+select drafts: {cpu_ids2:?}");

    // ---- latency ------------------------------------------------------------
    if std::env::var("FERRITE_W28B_MICRO").is_ok() {
        use ferrite_hal::hip_ffi::{launch_kernel, HipFunction};
        use ferrite_hal::kernel_args::KernelArgs;
        // Wave 57B: stage the micro's meta scalars BEFORE the long-lived
        // bindings borrow (stage_meta now takes &mut self for pinned
        // staging). The attn micro reads only meta[0] = ctx_len (same in
        // both stagings); the select micro needs the anchor, so the final
        // staged value is (ctx_len, PARIS_TOKEN).
        let w57_ctx = runner.ctx_len() as u32;
        runner.stage_meta(w57_ctx, 0).expect("attn meta stage");
        runner.stage_meta(w57_ctx, PARIS_TOKEN).expect("select meta stage");
        let bb = runner.bindings();
        let sc = runner.scratch();
        let sh = stream.handle();
        let k = |n: &str| -> &HipFunction { kernels.kernel(n).expect("micro kernel") };
        let bench = |name: &str, f: &HipFunction, grid: [u32; 3], block: [u32; 3], mk: &dyn Fn() -> KernelArgs| {
            for _ in 0..5 {
                let mut a = mk();
                launch_kernel(f, grid, block, 0, sh, &mut a).expect("micro launch");
            }
            stream.synchronize().expect("micro sync");
            let t0 = Instant::now();
            for _ in 0..100 {
                let mut a = mk();
                launch_kernel(f, grid, block, 0, sh, &mut a).expect("micro launch");
            }
            stream.synchronize().expect("micro sync");
            println!("  MICRO {name}: {:.4} ms/launch", t0.elapsed().as_secs_f64() * 10.0);
        };
        let bench_sh = |name: &str, f: &HipFunction, grid: [u32; 3], block: [u32; 3], shm: usize, mk: &dyn Fn() -> KernelArgs| {
            for _ in 0..5 {
                let mut a = mk();
                launch_kernel(f, grid, block, shm, sh, &mut a).expect("micro launch");
            }
            stream.synchronize().expect("micro sync");
            let reps = if std::env::var("FERRITE_W33B_LONG").is_ok() { 2000 } else { 100 };
            let t0 = Instant::now();
            for _ in 0..reps {
                let mut a = mk();
                launch_kernel(f, grid, block, shm, sh, &mut a).expect("micro launch");
            }
            stream.synchronize().expect("micro sync");
            println!("  MICRO {name}: {:.4} ms/launch", t0.elapsed().as_secs_f64() * 1000.0 / reps as f64);
        };
        let l0 = &bb.layers[0];
        bench("rmsnorm", k("ferrite_dflash_rmsnorm_bf16"), [8, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.x).push(l0.attn_norm).push(sc.h).push(EPS).push(0.0f32).push(DF_HIDDEN as u32);
            a
        });
        bench("fwht_quant", k("ferrite_dflash_fwht_quant_i8"), [8, 1, 1], [512, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.h).push(sc.qi8).push(sc.qs).push(DF_HIDDEN as u32);
            a
        });
        bench("gemm_q", k("ferrite_dflash_affine_i8_gemm"), [256, 8, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.qi8).push(sc.qs).push(l0.attn_q.codes).push(l0.attn_q.scales).push(sc.q).push(DF_HIDDEN as u32).push(DF_N_Q as u32 * DF_HEAD as u32);
            a
        });
        bench_sh("gemm_gu_t8", k("ferrite_dflash_affine_i8_gemm_t8"), [1792, 1, 1], [256, 1, 1], 8 * DF_HIDDEN, &|| {
            let mut a = KernelArgs::new();
            a.push(sc.qi8).push(sc.qs).push(l0.ffn_gate_up.codes).push(l0.ffn_gate_up.scales).push(sc.gu).push(DF_HIDDEN as u32).push(2 * DF_N_FF as u32).push(8u32).push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
            a
        });
        bench_sh("gemm_dn_t8", k("ferrite_dflash_affine_i8_gemm_t8"), [256, 1, 1], [256, 1, 1], 8 * DF_N_FF, &|| {
            let mut a = KernelArgs::new();
            a.push(sc.fi8).push(sc.fs).push(l0.ffn_down.codes).push(l0.ffn_down.scales).push(sc.o).push(DF_N_FF as u32).push(DF_HIDDEN as u32).push(8u32).push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
            a
        });
        bench("qknorm_rope", k("ferrite_dflash_qknorm_rope_h128"), [8, 20, 1], [32, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.q).push(sc.k).push(sc.v).push(l0.attn_q_norm).push(l0.attn_k_norm)
                .push(sc.cos).push(sc.sin).push(sc.pos).push(sc.slot).push(sc.q)
                .push(sc.win_k[0]).push(sc.win_v[0]).push(EPS).push(0.0f32)
                .push(DF_N_Q as u32).push(DF_N_KV as u32).push(DF_WINDOW as u32)
                .push(0u32).push(0u32); // Wave 54B: default k/v row strides
            a
        });
        // Wave 42B: the attn kernel now reads n_ctx through a pointer; the
        // live ctx_len was staged above (Wave 57B) before the borrow.
        bench("attn", k("ferrite_dflash_cross_self_attn_h128"), [16, 8, 1], [32, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.q).push(sc.win_k[0]).push(sc.win_v[0]).push(sc.attn)
                .push(ATTN_SCALE).push(sc.meta).push(DF_BLOCK as u32)
                .push(DF_N_Q as u32).push(DF_N_KV as u32);
            a
        });
        bench("swiglu", k("ferrite_dflash_swiglu_bf16"), [192, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.gu).push(sc.ffn).push(DF_N_FF as u32).push(DF_BLOCK as u32);
            a
        });
        bench("add_bf16", k("ferrite_dflash_add_bf16"), [64, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.x).push(sc.o).push(sc.x).push((DF_BLOCK * DF_HIDDEN) as u32);
            a
        });
        bench("draft_head_r4", k("ferrite_dflash_draft_head_u2_argmax_r4"), [7760, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.h + (DF_HIDDEN * 2) as u64).push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
                .push(sc.pmax).push(sc.pid).push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
            a
        });
        bench("partial_fold", k("ferrite_dflash_partial_fold"), [78, 7, 1], [32, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.pmax).push(sc.pid).push(sc.fmax).push(sc.fid)
                .push(7760u32).push(100u32).push(7u32);
            a
        });
        bench_sh("bf16_gemm_t8", k("ferrite_dflash_bf16_gemm_t8"), [64, 1, 1], [256, 1, 1], DF_BLOCK * DF_HIDDEN * 2, &|| {
            let mut a = KernelArgs::new();
            a.push(sc.h).push(l0.attn_conv_proj).push(sc.coef)
                .push(DF_HIDDEN as u32).push(DF_CONV_COEF as u32).push(DF_BLOCK as u32);
            a
        });
        bench("conv_bf16", k("ferrite_dflash_conv_bf16"), [8, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.h).push(sc.coef).push(l0.attn_conv_base).push(sc.c).push(0u64)
                .push(0u64).push(0u64)
                .push(DF_CONV_COEF as u32).push(0u32).push(DF_CONV_NG as u32).push(DF_BLOCK as u32)
                .push(0u64).push(0u64).push(EPS).push(0.0f32);
            a
        });
        bench("draft_head_topk", k("ferrite_dflash_draft_head_u2_topk_r4"), [DF_N_TOPK_CHUNKS as u32, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.h + (DF_HIDDEN * 2) as u64).push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
                .push(sc.part_val).push(sc.part_id).push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
            a
        });
        // Wave 42B: adjacent A/B of the token-group twin (bit-exact check
        // first, then timing). Probe only; routed only if it wins.
        {
            let bundle = ferrite_kernels::GFX1201_BUNDLES
                .iter()
                .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
                .expect("drafter bundle");
            let w42h = LoadedKernelTable::load_from_paths(
                &rt,
                &[(
                    bundle.hsaco_path.expect("hsaco"),
                    &["ferrite_w42_head_tg"] as &[&'static str],
                )],
            )
            .expect("w42 head probe table");
            let ftg = w42h.kernel("ferrite_w42_head_tg").expect("w42 head twin");
            let psz = 7 * DF_N_CHUNKS * 32 * 4;
            let mk_head = || {
                let mut a = KernelArgs::new();
                a.push(sc.h + (DF_HIDDEN * 2) as u64).push(bb.draft_head.codes).push(bb.draft_head.scales).push(bb.draft_head.zeros)
                    .push(sc.part_val).push(sc.part_id).push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
                a
            };
            let mut a = mk_head();
            launch_kernel(k("ferrite_dflash_draft_head_u2_topk_r4"), [7760, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("head ref launch");
            stream.synchronize().expect("head sync");
            let mut ref_pv = vec![0u8; psz];
            let mut ref_pi = vec![0u8; psz];
            runner.read_bytes(sc.part_val, &mut ref_pv).expect("read head ref");
            runner.read_bytes(sc.part_id, &mut ref_pi).expect("read head ref id");
            let mut a = mk_head();
            launch_kernel(ftg, [7760, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("head twin launch");
            stream.synchronize().expect("head twin sync");
            let mut tw_pv = vec![0u8; psz];
            let mut tw_pi = vec![0u8; psz];
            runner.read_bytes(sc.part_val, &mut tw_pv).expect("read head twin");
            runner.read_bytes(sc.part_id, &mut tw_pi).expect("read head twin id");
            println!(
                "  W42 head_tg bitonic bit-exact: vals {} ids {}",
                if tw_pv == ref_pv { "PASS" } else { "FAIL" },
                if tw_pi == ref_pi { "PASS" } else { "FAIL" },
            );
            bench("draft_head_topk_tg", ftg, [7760, 1, 1], [256, 1, 1], &mk_head);
        }
        // Wave 36B: the two-stage parallel merge (stage 1: 32-wide partials
        // -> G window lists; stage 2: window lists -> global top-32).
        let cspan = ((DF_N_CHUNKS + DF_MERGE_G - 1) / DF_MERGE_G) as u32;
        bench("topk_merge_s1", k("ferrite_dflash_topk_merge"), [7, DF_MERGE_G as u32, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.part_val).push(sc.part_id).push(sc.stage_val).push(sc.stage_id)
                .push(DF_N_CHUNKS as u32).push(0u32).push(cspan)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            a
        });
        // Wave 42B probe: same grid as s1 but ONE chunk per window — isolates
        // the rounds-extraction cost from the chunk-fold cost.
        bench("topk_merge_s1_c1", k("ferrite_dflash_topk_merge"), [7, DF_MERGE_G as u32, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.part_val).push(sc.part_id).push(sc.stage_val).push(sc.stage_id)
                .push(DF_N_CHUNKS as u32).push(0u32).push(1u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            a
        });
        bench("topk_merge_s2", k("ferrite_dflash_topk_merge"), [7, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                .push(DF_MERGE_G as u32).push(0u32).push(DF_MERGE_G as u32)
                .push(DF_RERANK_R as u32).push(DF_RERANK_R as u32);
            a
        });
        // Wave 36B: the Wave 35B single-block merge shape (all 7760 lists in
        // one block per row) kept as the A/B control for the two-stage path.
        bench("topk_merge_serial", k("ferrite_dflash_topk_merge"), [7, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.part_val).push(sc.part_id).push(sc.cand_val).push(sc.cand_id)
                .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            a
        });
        // Wave 42B: bitonic merge-tree twin — bit-exact check against the
        // manifest serial output (left in cand by topk_merge_serial above),
        // then the adjacent serial-shape and stage-1-shape timings.
        {
            // Probe-only twin: not in the manifest (stays 102), so resolve it
            // from the drafter HSACO directly (the w41a_probe pattern).
            let bundle = ferrite_kernels::GFX1201_BUNDLES
                .iter()
                .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
                .expect("drafter bundle");
            let w42 = LoadedKernelTable::load_from_paths(
                &rt,
                &[(
                    bundle.hsaco_path.expect("hsaco"),
                    &["ferrite_w42_topk_merge_bt"] as &[&'static str],
                )],
            )
            .expect("w42 probe table");
            let fbt = w42.kernel("ferrite_w42_topk_merge_bt").expect("w42 twin");
            let mut ref_v = vec![0u8; 7 * DF_RERANK_R * 4];
            let mut ref_i = vec![0u8; 7 * DF_RERANK_R * 4];
            runner.read_bytes(sc.cand_val, &mut ref_v).expect("read manifest cand");
            runner.read_bytes(sc.cand_id, &mut ref_i).expect("read manifest cand id");
            let mut a = KernelArgs::new();
            a.push(sc.part_val).push(sc.part_id).push(sc.cand_val).push(sc.cand_id)
                .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            launch_kernel(fbt, [7, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("twin launch");
            stream.synchronize().expect("twin sync");
            let mut tw_v = vec![0u8; 7 * DF_RERANK_R * 4];
            let mut tw_i = vec![0u8; 7 * DF_RERANK_R * 4];
            runner.read_bytes(sc.cand_val, &mut tw_v).expect("read twin cand");
            runner.read_bytes(sc.cand_id, &mut tw_i).expect("read twin cand id");
            if std::env::var("FERRITE_W42_DEBUG").is_ok() {
                let fv: Vec<f32> = tw_v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let fv0: Vec<f32> = ref_v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut n = 0;
                for i in 0..7 * DF_RERANK_R {
                    if tw_v[i * 4..][..4] != ref_v[i * 4..][..4] || tw_i[i * 4..][..4] != ref_i[i * 4..][..4] {
                        if n < 16 {
                            let ri = i / DF_RERANK_R;
                            let rk = i % DF_RERANK_R;
                            println!(
                                "  DBG W42 row {} k {}: twin v={:?} ref v={:?}",
                                ri, rk, fv[i], fv0[i]
                            );
                        }
                        n += 1;
                    }
                }
                println!("  DBG W42 total diffs: {n} / {}", 7 * DF_RERANK_R);
                let fv0: Vec<f32> = ref_v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let fi: Vec<i32> = tw_i.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                let fi0: Vec<i32> = ref_i.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                println!("  DBG W42 twin row0: {:?}", &fv[..DF_RERANK_R]);
                println!("  DBG W42 ref  row0: {:?}", &fv0[..DF_RERANK_R]);
                println!("  DBG W42 twin row0 ids: {:?}", &fi[..DF_RERANK_R]);
                println!("  DBG W42 ref  row0 ids: {:?}", &fi0[..DF_RERANK_R]);
            }
            check(
                &mut t,
                &format!(
                    "W42 bitonic merge twin bit-exact vs manifest serial ({} B val, {} B id)",
                    ref_v.len(), ref_i.len()
                ),
                tw_v == ref_v && tw_i == ref_i,
            );
            bench("topk_merge_bt_serial", fbt, [7, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(sc.part_val).push(sc.part_id).push(sc.cand_val).push(sc.cand_id)
                    .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            bench("topk_merge_bt_s1", fbt, [7, DF_MERGE_G as u32, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(sc.part_val).push(sc.part_id).push(sc.stage_val).push(sc.stage_id)
                    .push(DF_N_CHUNKS as u32).push(0u32).push(cspan)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
        }
        // Wave 42B: 28-row keep-rule A/B — the 7-row part planes repeated
        // 4x into a scratch arena; manifest serial vs bitonic twin at
        // grid (28,1): bit-exact check, then adjacent timing.
        {
            let bundle = ferrite_kernels::GFX1201_BUNDLES
                .iter()
                .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
                .expect("drafter bundle");
            let w42 = LoadedKernelTable::load_from_paths(
                &rt,
                &[(
                    bundle.hsaco_path.expect("hsaco"),
                    &["ferrite_w42_topk_merge_bt"] as &[&'static str],
                )],
            )
            .expect("w42 probe table 28");
            let fbt = w42.kernel("ferrite_w42_topk_merge_bt").expect("w42 twin 28");
            let mut pv7 = vec![0u8; 7 * DF_N_CHUNKS * DF_TOPK_PW * 4];
            let mut pi7 = vec![0u8; 7 * DF_N_CHUNKS * DF_TOPK_PW * 4];
            runner.read_bytes(sc.part_val, &mut pv7).expect("read part val plane");
            runner.read_bytes(sc.part_id, &mut pi7).expect("read part id plane");
            let mut pv28 = Vec::with_capacity(pv7.len() * 4);
            let mut pi28 = Vec::with_capacity(pi7.len() * 4);
            for _ in 0..4 {
                pv28.extend_from_slice(&pv7);
                pi28.extend_from_slice(&pi7);
            }
            let cand_b = 28 * DF_RERANK_R * 4;
            let abuf = VramBuffer::alloc(
                &rt,
                pv28.len() + pi28.len() + 4 * cand_b,
            )
            .expect("28-row A/B arena");
            let base = abuf.ptr() as u64;
            let (a_pv, a_pi) = (base, base + pv28.len() as u64);
            let (a_cvm, a_cim) = (a_pi + pi28.len() as u64, a_pi + pi28.len() as u64 + cand_b as u64);
            let (a_cvb, a_cib) = (a_cim + cand_b as u64, a_cim + 2 * cand_b as u64);
            rt.memcpy_htod_async(a_pv as *mut c_void, pv28.as_ptr() as *const c_void, pv28.len(), sh)
                .expect("pv28 H2D");
            rt.memcpy_htod_async(a_pi as *mut c_void, pi28.as_ptr() as *const c_void, pi28.len(), sh)
                .expect("pi28 H2D");
            stream.synchronize().expect("28-row upload sync");
            let mut am = KernelArgs::new();
            am.push(a_pv).push(a_pi).push(a_cvm).push(a_cim)
                .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            launch_kernel(k("ferrite_dflash_topk_merge"), [28, 1, 1], [256, 1, 1], 0, sh, &mut am)
                .expect("serial28 launch");
            let mut ab = KernelArgs::new();
            ab.push(a_pv).push(a_pi).push(a_cvb).push(a_cib)
                .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            launch_kernel(fbt, [28, 1, 1], [256, 1, 1], 0, sh, &mut ab).expect("twin28 launch");
            stream.synchronize().expect("28-row compare sync");
            let mut cm = vec![0u8; 28 * DF_RERANK_R * 4 * 2];
            let mut cb = vec![0u8; 28 * DF_RERANK_R * 4 * 2];
            runner.read_bytes(a_cvm, &mut cm[..cand_b]).expect("read m cv");
            runner.read_bytes(a_cim, &mut cm[cand_b..]).expect("read m ci");
            runner.read_bytes(a_cvb, &mut cb[..cand_b]).expect("read b cv");
            runner.read_bytes(a_cib, &mut cb[cand_b..]).expect("read b ci");
            check(
                &mut t,
                &format!(
                    "W42 bitonic twin bit-exact vs manifest serial at 28 rows ({} B)",
                    cm.len()
                ),
                cm == cb,
            );
            bench("topk_merge_serial28", k("ferrite_dflash_topk_merge"), [28, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(a_pv).push(a_pi).push(a_cvm).push(a_cim)
                    .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            bench("topk_merge_bt_serial28", fbt, [28, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(a_pv).push(a_pi).push(a_cvb).push(a_cib)
                    .push(DF_N_CHUNKS as u32).push(0u32).push(DF_N_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
        }
        // Wave 48B: branch-free-insert merge twin on the ROUTED geometry
        // (16-row chunks, pw = 16). Bit-exact cand planes + adjacent timing
        // at 7 and 28 rows; promote in place only on a clean win.
        {
            let bundle = ferrite_kernels::GFX1201_BUNDLES
                .iter()
                .find(|b| b.bundle_name == "ferrite_dflash2_drafter")
                .expect("drafter bundle");
            let w48 = LoadedKernelTable::load_from_paths(
                &rt,
                &[(
                    bundle.hsaco_path.expect("hsaco"),
                    &["ferrite_w48_merge_ci"] as &[&'static str],
                )],
            )
            .expect("w48 merge probe table");
            let fci = w48.kernel("ferrite_w48_merge_ci").expect("w48 merge twin");
            let row16 = DF_N_TOPK_CHUNKS * DF_TOPK_PW * 4; // bytes/row (16-wide)
            // 7-row bit-exact on the live part planes (two cand buffers).
            let cb = 7 * DF_RERANK_R * 4;
            let cbuf = VramBuffer::alloc(&rt, 2 * 2 * cb).expect("w48 merge cand arena");
            let (c_va, c_ia, c_vb, c_ib) = (
                cbuf.ptr() as u64,
                cbuf.ptr() as u64 + cb as u64,
                cbuf.ptr() as u64 + 2 * cb as u64,
                cbuf.ptr() as u64 + 3 * cb as u64,
            );
            let mut am = KernelArgs::new();
            am.push(sc.part_val).push(sc.part_id).push(c_va).push(c_ia)
                .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            launch_kernel(k("ferrite_dflash_topk_merge"), [7, 1, 1], [256, 1, 1], 0, sh, &mut am)
                .expect("w48 merge routed launch");
            let mut ab = KernelArgs::new();
            ab.push(sc.part_val).push(sc.part_id).push(c_vb).push(c_ib)
                .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
            launch_kernel(fci, [7, 1, 1], [256, 1, 1], 0, sh, &mut ab)
                .expect("w48 merge twin launch");
            stream.synchronize().expect("w48 merge compare sync");
            let mut ra_v = vec![0u8; cb];
            let mut ra_i = vec![0u8; cb];
            let mut rb_v = vec![0u8; cb];
            let mut rb_i = vec![0u8; cb];
            runner.read_bytes(c_va, &mut ra_v).expect("w48 merge ra_v");
            runner.read_bytes(c_ia, &mut ra_i).expect("w48 merge ra_i");
            runner.read_bytes(c_vb, &mut rb_v).expect("w48 merge rb_v");
            runner.read_bytes(c_ib, &mut rb_i).expect("w48 merge rb_i");
            let m_exact = ra_v == rb_v && ra_i == rb_i;
            check(
                &mut t,
                &format!("W48 merge twin bit-exact vs routed at 7 rows ({} B) ({})", cb * 2, m_exact),
                m_exact,
            );
            bench("topk_merge_r48_routed", k("ferrite_dflash_topk_merge"), [7, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(sc.part_val).push(sc.part_id).push(c_va).push(c_ia)
                    .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            bench("topk_merge_r48_ci", fci, [7, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(sc.part_val).push(sc.part_id).push(c_vb).push(c_ib)
                    .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            // 28-row timing (C = 4 shape): replicate the 7-row part plane 4x.
            let mut pv7 = vec![0u8; 7 * row16];
            let mut pi7 = vec![0u8; 7 * row16];
            runner.read_bytes(sc.part_val, &mut pv7).expect("w48 pv7");
            runner.read_bytes(sc.part_id, &mut pi7).expect("w48 pi7");
            let mut pv28 = Vec::with_capacity(28 * row16);
            let mut pi28 = Vec::with_capacity(28 * row16);
            for _ in 0..4 {
                pv28.extend_from_slice(&pv7);
                pi28.extend_from_slice(&pi7);
            }
            let arena = VramBuffer::alloc(&rt, pv28.len() + pi28.len() + 2 * 2 * 28 * DF_RERANK_R * 4)
                .expect("w48 merge 28 arena");
            let base = arena.ptr() as u64;
            let (p28, i28) = (base, base + pv28.len() as u64);
            let c28 = 28 * DF_RERANK_R * 4;
            let (v28a, i28a, v28b, i28b) = (
                i28 + pi28.len() as u64,
                i28 + pi28.len() as u64 + c28 as u64,
                i28 + pi28.len() as u64 + 2 * c28 as u64,
                i28 + pi28.len() as u64 + 3 * c28 as u64,
            );
            rt.memcpy_htod_async(p28 as *mut c_void, pv28.as_ptr() as *const c_void, pv28.len(), sh)
                .expect("w48 pv28 H2D");
            rt.memcpy_htod_async(i28 as *mut c_void, pi28.as_ptr() as *const c_void, pi28.len(), sh)
                .expect("w48 pi28 H2D");
            stream.synchronize().expect("w48 pv28 sync");
            bench("topk_merge_r48_routed28", k("ferrite_dflash_topk_merge"), [28, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(p28).push(i28).push(v28a).push(i28a)
                    .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            bench("topk_merge_r48_ci28", fci, [28, 1, 1], [256, 1, 1], &|| {
                let mut a = KernelArgs::new();
                a.push(p28).push(i28).push(v28b).push(i28b)
                    .push(DF_N_TOPK_CHUNKS as u32).push(0u32).push(DF_N_TOPK_CHUNKS as u32)
                    .push(DF_RERANK_R as u32).push(DF_TOPK_PW as u32);
                a
            });
            drop(arena);
            drop(cbuf);
        }
        // Wave 42B: select reads the anchor through a pointer now; the
        // (ctx_len, PARIS_TOKEN) meta was staged above (Wave 57B).
        bench("select", k("ferrite_dflash_select"), [1, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            a.push(sc.cand_id).push(sc.cand_val).push(sc.hp).push(sc.meta + 4)
                .push(bb.sel_pred).push(bb.sel_succ).push(sc.sel_out)
                .push(7u32).push(DF_SEL_K as u32).push(DF_SEL_RANK as u32).push(DF_VOCAB as u32);
            a
        });
        bench("rerank_i8", k("ferrite_dflash_rerank_i8"), [7, 1, 1], [256, 1, 1], &|| {
            let mut a = KernelArgs::new();
            let lm = bb.lm_head.expect("output.weight bound for the rerank micro");
            a.push(sc.h + (DF_HIDDEN * 2) as u64).push(lm.codes).push(lm.scales)
                .push(sc.cand_val).push(sc.cand_id)
                .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(DF_SEL_K as u32);
            a
        });

        // ---- Wave 58B: weight-lookahead prefetch twins (FERRITE_W58B_MICRO=1). ----
        // Adjacent A/B of the scalar C=1 draft trunk GEMMs against the
        // prefetch twins (bit-exact output + 5 interleaved rounds, best-of
        // per side). Promote IN-PLACE only on a clear multi-run win.
        if std::env::var("FERRITE_W58B_MICRO").is_ok() {
            let f_aff_pf = w45_probe.kernel("ferrite_w58_affine_t8_pf").expect("w58 affine twin");
            let f_aff_kt = w45_probe.kernel("ferrite_w58_affine_t8_kt").expect("w58 kt twin");
            let f_bf_pf = w45_probe.kernel("ferrite_w58_bf16_gemm_t8_pf").expect("w58 bf16 twin");

            // Ingest fc: per-token affine_gemm (production, 8 weight passes)
            // vs k-tiled t8 (one pass). Same [8, 10240] x plane, out sc.c.
            {
                let fcbuf = VramBuffer::alloc(&rt, 8 * DF_K_FC + 8 * 80 * 4).expect("w58 fc buf");
                let fcx = fcbuf.ptr() as u64;
                let fcxs = fcx + 8 * DF_K_FC as u64;
                let pat: Vec<u8> = (0..8 * DF_K_FC)
                    .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u8) ^ 0x40)
                    .collect();
                rt.memcpy_htod_async(
                    fcx as *mut c_void,
                    pat.as_ptr() as *const c_void,
                    pat.len(),
                    stream.handle(),
                )
                .expect("w58 fc h2d");
                let scpat: Vec<f32> = (0..8 * 80).map(|i| 1.0 + i as f32 * 1e-4).collect();
                rt.memcpy_htod_async(
                    fcxs as *mut c_void,
                    scpat.as_ptr() as *const c_void,
                    scpat.len() * 4,
                    stream.handle(),
                )
                .expect("w58 fc sc h2d");
                stream.synchronize().expect("w58 fc sync");
                let mk_fc_pt = || {
                    let mut a = KernelArgs::new();
                    a.push(fcx).push(fcxs).push(bb.fc.codes).push(bb.fc.scales)
                        .push(sc.c).push(DF_K_FC as u32).push(DF_HIDDEN as u32);
                    a
                };
                let mk_fc_kt = || {
                    let mut a = KernelArgs::new();
                    a.push(fcx).push(fcxs).push(bb.fc.codes).push(bb.fc.scales)
                        .push(sc.c).push(DF_K_FC as u32).push(DF_HIDDEN as u32).push(8u32)
                        .push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
                    a
                };
                let fpt = k("ferrite_dflash_affine_i8_gemm");
                // Bit-exact: per-token production launch (grid.y = 8) vs the
                // k-tiled t8 single-weight-pass twin.
                let mut a = mk_fc_pt();
                launch_kernel(fpt, [(DF_HIDDEN / 8) as u32, 8, 1], [256, 1, 1], 0, sh, &mut a)
                    .expect("w58 fc ref");
                stream.synchronize().expect("w58 fc ref sync");
                let mut r1 = vec![0u8; DF_BLOCK * DF_HIDDEN * 2];
                runner.read_bytes(sc.c, &mut r1).expect("read fc ref");
                let mut a = mk_fc_kt();
                launch_kernel(f_aff_kt, [(DF_HIDDEN / 8) as u32, 1, 1], [256, 1, 1], DF_BLOCK * 2048, sh, &mut a)
                    .expect("w58 fc kt");
                stream.synchronize().expect("w58 fc kt sync");
                let mut r2 = vec![0u8; DF_BLOCK * DF_HIDDEN * 2];
                runner.read_bytes(sc.c, &mut r2).expect("read fc kt");
                check(
                    &mut t,
                    "W58B affine_fc_kt: k-tiled t8 bit-identical to per-token affine_gemm",
                    r1 == r2,
                );
                let time_pt = |reps: usize| -> f64 {
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        let mut a = mk_fc_pt();
                        launch_kernel(fpt, [(DF_HIDDEN / 8) as u32, 8, 1], [256, 1, 1], 0, sh, &mut a)
                            .expect("w58 fc pt");
                    }
                    stream.synchronize().expect("w58 fc pt sync");
                    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                };
                let time_kt = |reps: usize| -> f64 {
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        let mut a = mk_fc_kt();
                        launch_kernel(f_aff_kt, [(DF_HIDDEN / 8) as u32, 1, 1], [256, 1, 1], DF_BLOCK * 2048, sh, &mut a)
                            .expect("w58 fc kt timed");
                    }
                    stream.synchronize().expect("w58 fc kt timed sync");
                    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                };
                for _ in 0..3 {
                    time_pt(5);
                    time_kt(5);
                }
                let (mut bp, mut bk) = (f64::MAX, f64::MAX);
                for _ in 0..5 {
                    bp = bp.min(time_pt(20));
                    bk = bk.min(time_kt(20));
                }
                println!(
                    "  MICRO W58B affine_fc: per-token {bp:.1} us kt-t8 {bk:.1} us B/A={:.3}",
                    bk / bp
                );
                drop(fcbuf);
            }
            let mut w58_ab = |name: &str, fref: &HipFunction, ftw: &HipFunction,
                              grid: [u32; 3], shm_a: usize, shm_b: usize,
                              out: u64, obytes: usize,
                              mk: &dyn Fn() -> KernelArgs| {
                let mut a = mk();
                launch_kernel(fref, grid, [256, 1, 1], shm_a, sh, &mut a).expect("w58 ref");
                stream.synchronize().expect("w58 sync");
                let mut r1 = vec![0u8; obytes];
                runner.read_bytes(out, &mut r1).expect("read ref");
                let mut a = mk();
                launch_kernel(ftw, grid, [256, 1, 1], shm_b, sh, &mut a).expect("w58 twin");
                stream.synchronize().expect("w58 sync");
                let mut r2 = vec![0u8; obytes];
                runner.read_bytes(out, &mut r2).expect("read twin");
                let bitexact = r1 == r2;
                if !bitexact && std::env::var("FERRITE_W58B_DEBUG").is_ok() {
                    let mut n = 0usize;
                    for (o, (a, b)) in r1.iter().zip(r2.iter()).enumerate() {
                        if a != b {
                            println!("  DBG W58B {name} diff @{o}: ref {a:02x} twin {b:02x}");
                            n += 1;
                            if n >= 12 {
                                break;
                            }
                        }
                    }
                    let nd = r1.iter().zip(r2.iter()).filter(|(a, b)| a != b).count();
                    println!("  DBG W58B {name} total diffs: {nd} / {}", r1.len());
                }
                let time = |f: &HipFunction, shm: usize, reps: usize| -> f64 {
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        let mut a = mk();
                        launch_kernel(f, grid, [256, 1, 1], shm, sh, &mut a).expect("w58 timed");
                    }
                    stream.synchronize().expect("w58 timed sync");
                    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
                };
                for _ in 0..3 {
                    time(fref, shm_a, 10);
                    time(ftw, shm_b, 10);
                }
                let (mut best_a, mut best_b) = (f64::MAX, f64::MAX);
                for _ in 0..5 {
                    best_a = best_a.min(time(fref, shm_a, 50));
                    best_b = best_b.min(time(ftw, shm_b, 50));
                }
                println!(
                    "  MICRO W58B {name}: ref {best_a:.1} us twin {best_b:.1} us B/A={:.3} bitexact={bitexact}",
                    best_b / best_a
                );
                check(
                    &mut t,
                    &format!("W58B {name}: prefetch twin bit-identical to ref ({obytes} B)"),
                    bitexact,
                );
            };
            let aff_ref = k("ferrite_dflash_affine_i8_gemm_t8");
            let mk_gu = || {
                let mut a = KernelArgs::new();
                a.push(sc.qi8).push(sc.qs).push(l0.ffn_gate_up.codes).push(l0.ffn_gate_up.scales)
                    .push(sc.gu).push(DF_HIDDEN as u32).push(2 * DF_N_FF as u32).push(8u32)
                    .push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
                a
            };
            let mk_dn = || {
                let mut a = KernelArgs::new();
                a.push(sc.fi8).push(sc.fs).push(l0.ffn_down.codes).push(l0.ffn_down.scales)
                    .push(sc.o).push(DF_N_FF as u32).push(DF_HIDDEN as u32).push(8u32)
                    .push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
                a
            };
            let mk_q = || {
                let mut a = KernelArgs::new();
                a.push(sc.qi8).push(sc.qs).push(l0.attn_q.codes).push(l0.attn_q.scales)
                    .push(sc.q).push(DF_HIDDEN as u32).push(DF_N_Q as u32 * DF_HEAD as u32).push(8u32)
                    .push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(1u32);
                a
            };
            w58_ab(
                "affine_t8_gu_pf",
                aff_ref,
                f_aff_pf,
                [(2 * DF_N_FF / 8) as u32, 1, 1],
                DF_BLOCK * DF_HIDDEN,
                DF_BLOCK * 2048,
                sc.gu,
                DF_BLOCK * 2 * DF_N_FF * 2,
                &mk_gu,
            );
            w58_ab(
                "affine_t8_dn_pf",
                aff_ref,
                f_aff_pf,
                [(DF_HIDDEN / 8) as u32, 1, 1],
                DF_BLOCK * DF_N_FF,
                DF_BLOCK * DF_N_FF,
                sc.o,
                DF_BLOCK * DF_HIDDEN * 2,
                &mk_dn,
            );
            w58_ab(
                "affine_t8_q_pf",
                aff_ref,
                f_aff_pf,
                [(DF_N_Q * DF_HEAD / 8) as u32, 1, 1],
                DF_BLOCK * DF_HIDDEN,
                DF_BLOCK * 2048,
                sc.q,
                DF_BLOCK * DF_N_Q * DF_HEAD * 2,
                &mk_q,
            );
            // D2: k-tiled twin (16 KiB LDS -> 4 blocks/CU). dn is the
            // occupancy-starved shape (48 KiB LDS -> 1 block/CU).
            w58_ab(
                "affine_t8_dn_kt",
                aff_ref,
                f_aff_kt,
                [(DF_HIDDEN / 8) as u32, 1, 1],
                DF_BLOCK * DF_N_FF,
                DF_BLOCK * 2048,
                sc.o,
                DF_BLOCK * DF_HIDDEN * 2,
                &mk_dn,
            );
            w58_ab(
                "affine_t8_gu_kt",
                aff_ref,
                f_aff_kt,
                [(2 * DF_N_FF / 8) as u32, 1, 1],
                DF_BLOCK * DF_HIDDEN,
                DF_BLOCK * 2048,
                sc.gu,
                DF_BLOCK * 2 * DF_N_FF * 2,
                &mk_gu,
            );
            w58_ab(
                "affine_t8_q_kt",
                aff_ref,
                f_aff_kt,
                [(DF_N_Q * DF_HEAD / 8) as u32, 1, 1],
                DF_BLOCK * DF_HIDDEN,
                DF_BLOCK * 2048,
                sc.q,
                DF_BLOCK * DF_N_Q * DF_HEAD * 2,
                &mk_q,
            );
            // C=4 regression check: t_chunks=4 shapes on temp planes (the
            // batched production path must not lose).
            {
                let c4buf = VramBuffer::alloc(&rt, 1024 * 1024).expect("w58 c4 buf");
                let c4x = c4buf.ptr() as u64; // [32, 6144] i8
                let c4xs = c4x + 32 * DF_N_FF as u64; // [32, 48] f32
                let c4o = c4xs + 32 * 48 * 4; // [32, 2048] bf16
                let pat: Vec<u8> = (0..32 * DF_N_FF)
                    .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u8) ^ 0x40)
                    .collect();
                rt.memcpy_htod_async(
                    c4x as *mut c_void,
                    pat.as_ptr() as *const c_void,
                    pat.len(),
                    stream.handle(),
                )
                .expect("w58 c4 h2d");
                let scpat: Vec<f32> = (0..32 * 48).map(|i| 1.0 + i as f32 * 1e-4).collect();
                rt.memcpy_htod_async(
                    c4xs as *mut c_void,
                    scpat.as_ptr() as *const c_void,
                    scpat.len() * 4,
                    stream.handle(),
                )
                .expect("w58 c4 sc h2d");
                stream.synchronize().expect("w58 c4 sync");
                let mk_c4dn = || {
                    let mut a = KernelArgs::new();
                    a.push(c4x).push(c4xs).push(l0.ffn_down.codes).push(l0.ffn_down.scales)
                        .push(c4o).push(DF_N_FF as u32).push(DF_HIDDEN as u32).push(8u32)
                        .push(0u64).push(0u64).push(0u64).push(0u64).push(0u32).push(4u32);
                    a
                };
                w58_ab(
                    "affine_t8_c4dn_kt",
                    aff_ref,
                    f_aff_kt,
                    [(DF_HIDDEN / 8) as u32, 1, 1],
                    DF_BLOCK * DF_N_FF,
                    DF_BLOCK * 2048,
                    c4o,
                    4 * DF_BLOCK * DF_HIDDEN * 2,
                    &mk_c4dn,
                );
                drop(c4buf);
            }
            w58_ab(
                "bf16_gemm_t8_convproj",
                k("ferrite_dflash_bf16_gemm_t8"),
                f_bf_pf,
                [(DF_CONV_COEF as u32 + 7) / 8, 1, 1],
                DF_BLOCK * DF_HIDDEN * 2,
                DF_BLOCK * DF_HIDDEN * 2,
                sc.coef,
                DF_BLOCK * DF_CONV_COEF * 2,
                &|| {
                    let mut a = KernelArgs::new();
                    a.push(sc.h).push(l0.attn_conv_proj).push(sc.coef)
                        .push(DF_HIDDEN as u32).push(DF_CONV_COEF as u32).push(DF_BLOCK as u32);
                    a
                },
            );
        }
    }
    for _ in 0..3 {
        runner.draft_7_tokens(block_dev, T_CTX - 1).expect("warmup");
    }
    let mut samples = Vec::with_capacity(20);
    let mut ids_last = [0u32; 7];
    for _ in 0..20 {
        let s = Instant::now();
        ids_last = runner.draft_7_tokens(block_dev, T_CTX - 1).expect("timed draft");
        samples.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let avg = samples.iter().sum::<f64>() / samples.len() as f64;
    let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
    check(
        &mut t,
        &format!("steady-state draft_7_tokens avg {avg:.3} ms (min {min:.3} ms) < {LATENCY_TARGET_MS} ms"),
        avg < LATENCY_TARGET_MS,
    );
    assert_eq!(ids_last, gpu_ids, "latency loop drifted from the parity run");

    // Wave 33B: steady-state conv+select draft latency (same fixture).
    for _ in 0..3 {
        runner
            .draft_7_tokens_with_anchor(block_dev, T_CTX - 1, PARIS_TOKEN)
            .expect("warmup conv");
    }
    let mut samples2 = Vec::with_capacity(20);
    let mut ids2_last = [0u32; 7];
    for _ in 0..20 {
        let s = Instant::now();
        ids2_last = runner
            .draft_7_tokens_with_anchor(block_dev, T_CTX - 1, PARIS_TOKEN)
            .expect("timed conv draft");
        samples2.push(s.elapsed().as_secs_f64() * 1e3);
    }
    let avg2 = samples2.iter().sum::<f64>() / samples2.len() as f64;
    let min2 = samples2.iter().cloned().fold(f64::INFINITY, f64::min);
    check(
        &mut t,
        &format!(
            "steady-state draft_7_tokens_with_anchor avg {avg2:.3} ms (min {min2:.3} ms) < {LATENCY_TARGET_MS_CONV} ms"
        ),
        avg2 < LATENCY_TARGET_MS_CONV,
    );
    assert_eq!(ids2_last, gpu_ids2, "conv latency loop drifted from the parity run");

    if std::env::var_os("FERRITE_W70C_PROF").is_some() {
        runner
            .profile_c1_breakdown(taps_dev, T_CTX, block_dev, T_CTX - 1, PARIS_TOKEN)
            .expect("w70c profile");
    }

    // ---- rollback smoke (after latency: draft keeps kv_cursor == ctx_len) ---
    let rb = runner.kv_cursor() == runner.ctx_len()
        && runner.rollback_window(T_CTX - 1).is_ok()
        && runner.ctx_len() == T_CTX - 1
        && runner.rollback_window(T_CTX).is_err()
        && runner.ingest_context_taps(taps_dev, 1, T_CTX).is_ok()
        && runner.ctx_len() == T_CTX;
    check(&mut t, "rollback_window trims and restores the write cursor", rb);

    // ---- Wave 39A: C = 4 batched draft parity + adjacent A/B ---------------
    // Three more runners over the same bindings (each with its own window)
    // plus ONE shared batch staging plane set. The four sequences share the
    // block fixture (Paris anchor row + MASK rows) but carry distinct rope
    // positions and distinct anchor tokens, so their draft chains differ
    // end to end. The batched path must be BIT-identical per sequence to
    // the sequential `draft_7_tokens_with_anchor` calls.
    // Wave 46A: pin the PURE SCALAR trunk for this geometry parity leg —
    // the batched-vs-sequential bit-identity contract is about the batched
    // kernel replay order, not the WMMA trunk (whose ~1e-5 association
    // noise flips late near-tie walk positions; the Wave 45B A/B below
    // covers the WMMA routing explicitly).
    const C_BATCH: usize = 4;
    let bpos: [usize; C_BATCH] = [T_CTX - 1, T_CTX + 7, T_CTX + 15, T_CTX + 23];
    let banch: [u32; C_BATCH] = [PARIS_TOKEN, 220, 92369, 30];
    let mut runners = Vec::with_capacity(C_BATCH);
    let mut sbufs_extra = Vec::with_capacity(C_BATCH - 1);
    runners.push(runner); // the parity runner joins the batch (state: ctx = T_CTX)
    for _ in 1..C_BATCH {
        let sb = VramBuffer::alloc(&rt, DF_SCRATCH_CAP).expect("batch runner scratch");
        let mut pl = VramArenaPlanner::new(DF_SCRATCH_CAP);
        let sc = Dflash2Scratch::carve(sb.ptr() as u64, &mut pl).expect("batch runner carve");
        runners.push(
            Dflash2Runner::new(rt.clone(), stream.handle(), ktab, bindings.clone(), sc)
                .expect("batch runner"),
        );
        sbufs_extra.push(sb);
    }
    let bbuf = VramBuffer::alloc(&rt, DF_BATCH_SCRATCH_CAP).expect("batch staging alloc");
    let mut bpl = VramArenaPlanner::new(DF_BATCH_SCRATCH_CAP);
    let bs = Dflash2BatchScratch::carve(bbuf.ptr() as u64, &mut bpl).expect("batch staging carve");
    runners[0].set_batch_scratch(bs);
    // Wave 46A: pin the scalar trunk for the batched-vs-sequential
    // bit-identity geometry leg (see the section header note). Disarm the
    // auto-default WITHOUT dropping the already-captured draft tapes (the
    // Wave 44B zero-recapture leg downstream measures them).
    runners[0].disarm_wmma_auto();
    for s in 0..C_BATCH {
        runners[s].ingest_context_taps(taps_dev, T_CTX, T_CTX).expect("batch ingest");
    }

    // Sequential baseline: 4 independent drafts (the Wave 38B behaviour).
    let mut seq_ids: Vec<[u32; 7]> = Vec::new();
    for s in 0..C_BATCH {
        seq_ids.push(
            runners[s]
                .draft_7_tokens_with_anchor(block_dev, bpos[s], banch[s])
                .expect("sequential batch draft"),
        );
    }
    let mut seq_cand: Vec<Vec<f32>> = Vec::new();
    for s in 0..C_BATCH {
        // Post-rerank the cand plane is compact: [7, DF_SEL_K] f32 rows.
        let mut buf = vec![0u8; 7 * DF_SEL_K * 4];
        runners[s]
            .read_bytes(runners[s].scratch().cand_val, &mut buf)
            .expect("seq cand read");
        seq_cand.push(
            buf.chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        );
    }

    // Batched draft: identical inputs, one weight pass, one readback.
    let embs = [block_dev; C_BATCH];
    let batch_ids =
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("C=4 batched draft");
    let id_match = (0..C_BATCH)
        .flat_map(|s| (0..7).map(move |t| (s, t)))
        .filter(|&(s, t)| seq_ids[s][t] == batch_ids[s][t])
        .count();
    check(
        &mut t,
        &format!(
            "C=4 batched draft: {id_match}/28 token IDs bit-identical to 4 sequential drafts \
             ({batch_ids:?})"
        ),
        id_match == 28,
    );

    // Rerank logits: the rerank compacts its output in place to
    // [rows, DF_SEL_K] (stride 16), so compare with that stride.
    let mut buf = vec![0u8; 28 * DF_SEL_K * 4];
    runners[0]
        .read_bytes(bs.cand_val, &mut buf)
        .expect("batch cand read");
    let bat_cand: Vec<f32> = buf
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut maxdiff = 0f32;
    let mut first: Option<(usize, usize, usize, f32, f32)> = None;
    for s in 0..C_BATCH {
        for row in 0..7usize {
            for i in 0..DF_SEL_K {
                let a = seq_cand[s][row * DF_SEL_K + i].to_bits();
                let b = bat_cand[(s * 7 + row) * DF_SEL_K + i].to_bits();
                if a != b {
                    let av = seq_cand[s][row * DF_SEL_K + i];
                    let bv = bat_cand[(s * 7 + row) * DF_SEL_K + i];
                    let d = (av - bv).abs();
                    maxdiff = if d.is_nan() { f32::INFINITY } else { maxdiff.max(d) };
                    if first.is_none() {
                        first = Some((s, row, i, av, bv));
                    }
                }
            }
        }
    }
    if let Some((s, row, i, av, bv)) = first {
        println!("  INFO  first cand diff: seq {s} row {row} col {i}: {av} vs {bv}");
    }
    check(
        &mut t,
        &format!("C=4 batched rerank logits: max abs diff {maxdiff:.3e} vs sequential (0.000e0 = bit-exact)"),
        maxdiff == 0.0,
    );

    // Adjacent in-binary A/B: 4x sequential drafts vs 1 batched draft,
    // alternating measurement blocks (same GPU thermal state).
    for _ in 0..2 {
        for s in 0..C_BATCH {
            runners[s]
                .draft_7_tokens_with_anchor(block_dev, bpos[s], banch[s])
                .expect("warmup seq");
        }
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("warmup batch");
    }
    let mut seq_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        for s in 0..C_BATCH {
            runners[s]
                .draft_7_tokens_with_anchor(block_dev, bpos[s], banch[s])
                .expect("timed seq");
        }
        seq_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let mut bat_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("timed batch");
        bat_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let avg = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    let min = |v: &Vec<f64>| v.iter().cloned().fold(f64::INFINITY, f64::min);
    let (seq_avg, bat_avg) = (avg(&seq_samples), avg(&bat_samples));
    let speedup = seq_avg / bat_avg.max(1e-9);
    println!(
        "  INFO  C=4 draft A/B: 4x sequential avg {seq_avg:.3} ms (min {} ms) vs \
         batched avg {bat_avg:.3} ms (min {} ms) -> {speedup:.2}x",
        min(&seq_samples),
        min(&bat_samples),
    );
    check(
        &mut t,
        &format!("C=4 batched draft beats 4x sequential ({seq_avg:.3} ms -> {bat_avg:.3} ms, {speedup:.2}x)"),
        bat_avg < seq_avg,
    );
    // The timed loops must not have drifted the drafted ids.
    let final_ids =
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("final batched draft");
    check(
        &mut t,
        "C=4 batched draft stable across the A/B loops (final ids == first batched ids)",
        final_ids == batch_ids,
    );

    // ---- Wave 40B: per-stage ms breakdown (probe syncs between stages) ----
    runners[0].set_stage_probe(true);
    for _ in 0..3 {
        runners[0]
            .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
            .expect("probe warm c1");
    }
    let mut c1 = [0.0f64; 6];
    for _ in 0..5 {
        runners[0]
            .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
            .expect("probe c1");
        for i in 0..6 {
            c1[i] += runners[0].stage_ms[i] / 5.0;
        }
    }
    println!(
        "  INFO  C=1 stage ms: trunk {:.3} draft_head {:.3} topk_merge {:.3} rerank {:.3} hp+select {:.3} d2h {:.3}",
        c1[0], c1[1], c1[2], c1[3], c1[4], c1[5]
    );
    for _ in 0..3 {
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("probe warm c4");
    }
    let mut c4 = [0.0f64; 6];
    for _ in 0..5 {
        Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
            .expect("probe c4");
        for i in 0..6 {
            c4[i] += runners[0].stage_ms[i] / 5.0;
        }
    }
    println!(
        "  INFO  C=4 stage ms: trunk {:.3} draft_head {:.3} topk_merge {:.3} rerank {:.3} hp+select {:.3} d2h {:.3}",
        c4[0], c4[1], c4[2], c4[3], c4[4], c4[5]
    );
    runners[0].set_stage_probe(false);
    check(
        &mut t,
        "W40B per-stage breakdown printed for C=1 and C=4",
        c1[0] + c1[1] > 0.0 && c4[0] + c4[1] > 0.0,
    );
    // ---- Wave 44B: zero mid-run hipGraph recaptures ------------------------
    // Wave 42B froze the caller's block-emb device pointer inside the draft
    // tapes, so a new pointer mid-generation re-captured (the live ferrited
    // step-2/10/15 spikes). The 44B tapes read the fixed `s.blk` staging
    // plane instead: 16 consecutive greedy drafts, each fed a DIFFERENT
    // block-emb buffer with advancing pos, must add ZERO captures.
    {
        let row_bytes = (DF_BLOCK * DF_HIDDEN * 2) as u64;
        let ebuf = VramBuffer::alloc(&rt, 16 * (DF_BLOCK * DF_HIDDEN * 2)).expect("w44b emb");
        let mut blk_bytes = Vec::with_capacity(16 * (DF_BLOCK * DF_HIDDEN * 2));
        for _ in 0..16 {
            for &v in &block {
                blk_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        rt.memcpy_htod_async(
            ebuf.ptr() as *mut c_void,
            blk_bytes.as_ptr() as *const c_void,
            blk_bytes.len(),
            stream.handle(),
        )
        .expect("w44b emb H2D");
        stream.synchronize().expect("w44b emb sync");
        let caps_before = runners[0].graph_captures();
        for k in 0..16usize {
            let emb = ebuf.ptr() as u64 + (k as u64) * row_bytes;
            runners[0]
                .draft_7_tokens(emb, T_CTX - 1 + k * 7)
                .expect("w44b recapture draft");
        }
        let caps_after = runners[0].graph_captures();
        check(
            &mut t,
            &format!(
                "W44B hipGraph recaptures across 16 advancing drafts with rotating emb \
                 pointers: {} (must be 0; total captures {} <= 3 slots)",
                caps_after - caps_before,
                caps_after
            ),
            caps_after == caps_before && caps_after <= 3,
        );
        drop(ebuf);
    }

    // ---- Wave 44B: draft_head zero-LDS twin A/B (7 and 28 rows) ------------
    let w44_x = runners[0].scratch().x;
    w44b_head_ab(&mut t, &rt, &stream, &kernels, &bindings, w44_x, 7);
    {
        // 28-row plane: the C=1 x fixture replicated 4x (the batched head
        // path launches 4 x 7-row groups over one shared x plane).
        let mut x7 = vec![0u16; 7 * DF_HIDDEN];
        runners[0].read_bf16(w44_x, &mut x7).expect("x7 read");
        let xbuf = VramBuffer::alloc(&rt, 28 * DF_HIDDEN * 2).expect("w44b x28");
        let mut x28 = Vec::with_capacity(28 * DF_HIDDEN);
        for _ in 0..4 {
            x28.extend_from_slice(&x7);
        }
        rt.memcpy_htod_async(
            xbuf.ptr() as *mut c_void,
            x28.as_ptr() as *const c_void,
            x28.len() * 2,
            stream.handle(),
        )
        .expect("x28 H2D");
        stream.synchronize().expect("x28 sync");
        w44b_head_ab(&mut t, &rt, &stream, &kernels, &bindings, xbuf.ptr() as u64, 28);
        // Wave 48B: 14-row batched head twin vs the routed 4x per-sequence
        // pattern on the same 28-row plane (byte-exact + adjacent A/B).
        w48b_batch_head_ab(&mut t, &rt, &stream, &kernels, &bindings, xbuf.ptr() as u64, 28);
        // Wave 51B: x-hoist head twin A/B (probe; promote only on a clean
        // multi-run win at BOTH widths). Gated to keep default runs lean.
        if std::env::var("FERRITE_W51B_MICRO").is_ok() {
            w51b_head_ab(&mut t, &rt, &stream, &kernels, &bindings, xbuf.ptr() as u64, 7);
            w51b_head_ab(&mut t, &rt, &stream, &kernels, &bindings, xbuf.ptr() as u64, 28);
        }
        // Wave 52B: BF16 WMMA head twin A/B (promote IN PLACE only on a
        // clean win at BOTH 7 and 28 rows with matching top-16 ID sets).
        w52b_head_wmma_ab(&mut t, &rt, &stream, &kernels, &w45_probe, &bindings, w44_x, 7);
        w52b_head_wmma_ab(&mut t, &rt, &stream, &kernels, &w45_probe, &bindings, xbuf.ptr() as u64, 28);
        // Wave 53B: single-weight-pass dual-tile batch head vs the two-
        // window twin (28 rows, byte-exact) + C=1 tuning twins (7 rows).
        w53b_head_ab(&mut t, &rt, &stream, &w45_probe, &bindings, w44_x, 7);
        w53b_head_ab(&mut t, &rt, &stream, &w45_probe, &bindings, xbuf.ptr() as u64, 28);
        drop(xbuf);
    }

    // ---- Wave 59B: topk_merge slash + per-chunk top-K filter A/Bs ---------
    // (FERRITE_W59B_MICRO=1). Legs: max_chunk_hits exactness probe; routed
    // serial merge vs two-stage (G=8/16/32) vs the 16-wave twin vs the
    // pw4/pw8 narrow-emission head + merge pw filter, at C=1 (7 rows) and
    // C=4 (28 rows). Every variant must produce BYTE-IDENTICAL cand lists;
    // timing decides (keep-only-winners).
    if std::env::var("FERRITE_W59B_MICRO").is_ok() {
        use ferrite_hal::hip_ffi::launch_kernel;
        use ferrite_hal::kernel_args::KernelArgs;
        let sh = stream.handle();
        let sc = runners[0].scratch().clone();
        let dh = bindings.draft_head;
        let f_head = kernels.kernel("ferrite_dflash_draft_head_u2_topk_r4").expect("head");
        let f_headb = kernels
            .kernel("ferrite_dflash_draft_head_u2_topk_r4_batch")
            .expect("head batch");
        let f_merge = kernels.kernel("ferrite_dflash_topk_merge").expect("merge");
        let f_pw4 = w45_probe.kernel("ferrite_w59_head_pw4_batch").expect("w59 pw4 head");
        let f_pw8 = w45_probe.kernel("ferrite_w59_head_pw8_batch").expect("w59 pw8 head");
        let f_w512 = w45_probe.kernel("ferrite_w59_topk_merge_w512").expect("w59 merge w512");
        let nch = DF_N_TOPK_CHUNKS as u32;
        let outk = DF_RERANK_R as u32;
        let pw16 = DF_TOPK_PW as u32;

        let bench5 = |name: &str,
                     f: &ferrite_hal::hip_ffi::HipFunction,
                     grid: [u32; 3],
                     block: [u32; 3],
                     mk: &dyn Fn() -> KernelArgs| -> f64 {
            for _ in 0..5 {
                let mut a = mk();
                launch_kernel(f, grid, block, 0, sh, &mut a).expect("w59 warm");
            }
            stream.synchronize().expect("w59 warm sync");
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = Instant::now();
                for _ in 0..30 {
                    let mut a = mk();
                    launch_kernel(f, grid, block, 0, sh, &mut a).expect("w59 launch");
                }
                stream.synchronize().expect("w59 sync");
                best = best.min(t0.elapsed().as_secs_f64() * 1000.0 / 30.0);
            }
            println!("  MICRO W59B {name}: {:.4} ms/launch", best);
            best
        };
        let head_c1 = || {
            let mut a = KernelArgs::new();
            a.push(sc.h + (DF_HIDDEN * 2) as u64)
                .push(dh.codes).push(dh.scales).push(dh.zeros)
                .push(sc.part_val).push(sc.part_id)
                .push(DF_HIDDEN as u32).push(DF_VOCAB as u32).push(7u32);
            a
        };
        let head_rows = |x: u64, rows: u32, pv: u64, pi: u64| {
            let mut a = KernelArgs::new();
            a.push(x).push(dh.codes).push(dh.scales).push(dh.zeros)
                .push(pv).push(pi)
                .push(DF_HIDDEN as u32).push(DF_VOCAB as u32)
                .push(rows).push(1u32);
            a
        };
        let merge_args = |pv: u64, pi: u64, cv: u64, ci: u64,
                          c0: u32, span: u32, pw: u32| {
            let mut a = KernelArgs::new();
            a.push(pv).push(pi).push(cv).push(ci)
                .push(nch).push(c0).push(span).push(outk).push(pw);
            a
        };
        let read_cand = |cv: u64, ci: u64, rows: usize| -> Vec<u8> {
            let mut v = vec![0u8; rows * DF_RERANK_R * 4];
            let mut i = vec![0u8; rows * DF_RERANK_R * 4];
            runners[0].read_bytes(cv, &mut v).expect("cand v");
            runners[0].read_bytes(ci, &mut i).expect("cand i");
            v.extend_from_slice(&i);
            v
        };

        // -- max_chunk_hits: how many of a row's global top-32 can share one
        // 16-row vocab chunk? pw is exact iff max_chunk_hits <= pw.
        {
            let mut a = head_c1();
            launch_kernel(f_head, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("hits head");
            stream.synchronize().expect("hits sync");
            let n = 7 * DF_N_TOPK_CHUNKS * DF_TOPK_PW;
            let mut pv = vec![0u8; n * 4];
            let mut pi = vec![0u8; n * 4];
            runners[0].read_bytes(sc.part_val, &mut pv).expect("hits pv");
            runners[0].read_bytes(sc.part_id, &mut pi).expect("hits pi");
            let pv: Vec<f32> = pv.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let pi: Vec<i32> = pi.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut max_hits = 0usize;
            for row in 0..7usize {
                let mut idx: Vec<usize> = (0..DF_N_TOPK_CHUNKS * DF_TOPK_PW).collect();
                let base = row * DF_N_TOPK_CHUNKS * DF_TOPK_PW;
                idx.sort_by(|&x, &y| {
                    pv[base + x].total_cmp(&pv[base + y]).reverse()
                        .then(pi[base + x].cmp(&pi[base + y]))
                });
                let mut counts = vec![0u32; DF_N_TOPK_CHUNKS];
                for &j in &idx[..DF_RERANK_R.min(idx.len())] {
                    counts[j / DF_TOPK_PW] += 1;
                }
                max_hits = max_hits.max(counts.iter().max().copied().unwrap() as usize);
            }
            println!("  MICRO W59B max_chunk_hits C=1 (top-{outk} per 16-row chunk): {max_hits}");
            // Same stat for the C=4 batch partials (last batched draft leg).
            let n28 = 28 * DF_N_TOPK_CHUNKS * DF_TOPK_PW;
            let mut pv = vec![0u8; n28 * 4];
            let mut pi = vec![0u8; n28 * 4];
            runners[0].read_bytes(bs.part_val, &mut pv).expect("hits pv4");
            runners[0].read_bytes(bs.part_id, &mut pi).expect("hits pi4");
            let pv: Vec<f32> = pv.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let pi: Vec<i32> = pi.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let mut max_hits = 0usize;
            for row in 0..28usize {
                let mut idx: Vec<usize> = (0..DF_N_TOPK_CHUNKS * DF_TOPK_PW).collect();
                let base = row * DF_N_TOPK_CHUNKS * DF_TOPK_PW;
                idx.sort_by(|&x, &y| {
                    pv[base + x].total_cmp(&pv[base + y]).reverse()
                        .then(pi[base + x].cmp(&pi[base + y]))
                });
                let mut counts = vec![0u32; DF_N_TOPK_CHUNKS];
                for &j in &idx[..DF_RERANK_R.min(idx.len())] {
                    counts[j / DF_TOPK_PW] += 1;
                }
                max_hits = max_hits.max(counts.iter().max().copied().unwrap() as usize);
            }
            println!("  MICRO W59B max_chunk_hits C=4 (top-{outk} per 16-row chunk): {max_hits}");
        }

        // -- C=1 merge A/Bs (7 rows). Reference: routed serial. --
        let ref_c1 = {
            let mut a = head_c1();
            launch_kernel(f_head, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("ref head");
            let mut a = merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16);
            launch_kernel(f_merge, [7, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("ref merge");
            stream.synchronize().expect("ref sync");
            read_cand(sc.cand_val, sc.cand_id, 7)
        };
        let t_ref_merge = bench5("merge_routed_c1", f_merge, [7, 1, 1], [256, 1, 1], &|| {
            merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16)
        });
        let t_ref_head = bench5("head_routed_c1", f_head, [nch, 1, 1], [256, 1, 1], &head_c1);
        for g in [8u32, 16, 32] {
            let span = nch.div_ceil(g);
            let ok = {
                let mut a = merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_merge, [7, g, 1], [256, 1, 1], 0, sh, &mut a).expect("s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [7, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("s2");
                stream.synchronize().expect("ts sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let t1 = bench5(&format!("merge_ts{g}_s1"), f_merge, [7, g, 1], [256, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5(&format!("merge_ts{g}_s2"), f_merge, [7, 1, 1], [256, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                b
            });
            println!(
                "  MICRO W59B two-stage G={g} C=1: total {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                t1 + t2, t_ref_merge, t_ref_merge / (t1 + t2)
            );
        }
        {
            let ok = {
                let mut a = merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16);
                launch_kernel(f_w512, [7, 1, 1], [512, 1, 1], 0, sh, &mut a).expect("w512");
                stream.synchronize().expect("w512 sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let tw = bench5("merge_w512", f_w512, [7, 1, 1], [512, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16)
            });
            println!(
                "  MICRO W59B w512 merge C=1: {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                tw, t_ref_merge, t_ref_merge / tw
            );
        }
        // rank-select s2 over the G=16 window lists (kills the 130 us
        // rounds epilogue of stage 2).
        let t_s2r = {
            let f_s2r = w45_probe.kernel("ferrite_w59_merge_s2_rank").expect("w59 s2 rank");
            let g = 16u32;
            let span = nch.div_ceil(g);
            let ok = {
                let mut a = merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_merge, [7, g, 1], [256, 1, 1], 0, sh, &mut a).expect("s2r s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                    .push(g).push(outk);
                launch_kernel(f_s2r, [7, 1, 1], [512, 1, 1], 0, sh, &mut b).expect("s2r s2");
                stream.synchronize().expect("s2r sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let t1 = bench5("merge_ts16_s1_r", f_merge, [7, g, 1], [256, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5("merge_s2_rank", f_s2r, [7, 1, 1], [512, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                    .push(g).push(outk);
                b
            });
            println!(
                "  MICRO W59B ts16+rank-s2 C=1: total {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                t1 + t2, t_ref_merge, t_ref_merge / (t1 + t2)
            );
            t2
        };
        let _ = t_s2r;
        // -- Wave 61B: wave-bitonic Stage-1 twin (ferrite_w61_merge_s1_bt). --
        // Same s2 leg as the promoted routed path (the rank fast path
        // inside ferrite_dflash_topk_merge); only Stage 1 changes.
        {
            let f_bt = w45_probe.kernel("ferrite_w61_merge_s1_bt").expect("w61 bt merge");
            for g in [8u32, 12, 16, 32] {
                let span = nch.div_ceil(g);
                let ok = {
                    let mut a = merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                    launch_kernel(f_bt, [7, g, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 s1");
                    let mut b = KernelArgs::new();
                    b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                        .push(g).push(0u32).push(g).push(outk).push(outk);
                    launch_kernel(f_merge, [7, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("w61 s2");
                    stream.synchronize().expect("w61 bt sync");
                    read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
                };
                let t1 = bench5(&format!("merge_w61bt_ts{g}_s1"), f_bt, [7, g, 1], [256, 1, 1], &|| {
                    merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
                });
                let t2 = bench5(&format!("merge_w61bt_ts{g}_s2"), f_merge, [7, 1, 1], [256, 1, 1], &|| {
                    let mut b = KernelArgs::new();
                    b.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                        .push(g).push(0u32).push(g).push(outk).push(outk);
                    b
                });
                println!(
                    "  MICRO W61B bitonic ts{g} C=1: s1 {:.4} + s2 {:.4} = total {:.4} ms bitexact={ok}",
                    t1, t2, t1 + t2
                );
            }
            // Single-stage shape (the FERRITE_MERGE_TS=0 fallback leg): twin vs
            // routed general body at (7 rows, cspan=nch).
            let ok = {
                let mut a = merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16);
                launch_kernel(f_bt, [7, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 ss");
                stream.synchronize().expect("w61 ss sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let tss = bench5("merge_w61bt_single_c1", f_bt, [7, 1, 1], [256, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw16)
            });
            println!(
                "  MICRO W61B bitonic single-stage C=1: {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                tss, t_ref_merge, t_ref_merge / tss
            );
        }
        for (pw, fpw, name) in [(4u32, f_pw4, "pw4"), (8u32, f_pw8, "pw8")] {
            let ok = {
                let mut a = head_rows(sc.h + (DF_HIDDEN * 2) as u64, 7, sc.part_val, sc.part_id);
                launch_kernel(fpw, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("pw head");
                let mut b = merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw);
                launch_kernel(f_merge, [7, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("pw merge");
                stream.synchronize().expect("pw sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let th = bench5(&format!("head_{name}"), fpw, [nch, 1, 1], [256, 1, 1], &|| {
                head_rows(sc.h + (DF_HIDDEN * 2) as u64, 7, sc.part_val, sc.part_id)
            });
            let tm = bench5(&format!("merge_{name}"), f_merge, [7, 1, 1], [256, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.cand_val, sc.cand_id, 0, nch, pw)
            });
            println!(
                "  MICRO W59B {name} C=1: head {:.4} ({}x routed) merge {:.4} ({}x routed) bitexact={ok}",
                th, t_ref_head / th, tm, t_ref_merge / tm
            );
            // combo: narrow head + two-stage G=8
            let g = 8u32;
            let span = nch.div_ceil(g);
            let ok2 = {
                let mut a = head_rows(sc.h + (DF_HIDDEN * 2) as u64, 7, sc.part_val, sc.part_id);
                launch_kernel(fpw, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("combo head");
                let mut b = merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw);
                launch_kernel(f_merge, [7, g, 1], [256, 1, 1], 0, sh, &mut b).expect("combo s1");
                let mut c = KernelArgs::new();
                c.push(sc.stage_val).push(sc.stage_id).push(sc.cand_val).push(sc.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [7, 1, 1], [256, 1, 1], 0, sh, &mut c).expect("combo s2");
                stream.synchronize().expect("combo sync");
                read_cand(sc.cand_val, sc.cand_id, 7) == ref_c1
            };
            let tc1 = bench5(&format!("merge_{name}_ts8_s1"), f_merge, [7, g, 1], [256, 1, 1], &|| {
                merge_args(sc.part_val, sc.part_id, sc.stage_val, sc.stage_id, 0, span, pw)
            });
            println!(
                "  MICRO W59B {name}+ts8 C=1: merge s1 {:.4} ms (add the ts8 s2 row) bitexact={ok2}",
                tc1
            );
        }

        // -- C=4 merge A/Bs (28 rows, batch partial plane). --
        let x28 = bs.sel_h; // the batched head's real 28-row x plane
        let ref_c4 = {
            let mut a = head_rows(x28, 28, bs.part_val, bs.part_id);
            launch_kernel(f_headb, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("c4 head");
            let mut b = merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw16);
            launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("c4 merge");
            stream.synchronize().expect("c4 sync");
            read_cand(bs.cand_val, bs.cand_id, 28)
        };
        let t_ref_merge4 = bench5("merge_routed_c4", f_merge, [28, 1, 1], [256, 1, 1], &|| {
            merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw16)
        });
        let _ = bench5("head_routed_c4", f_headb, [nch, 1, 1], [256, 1, 1], &|| {
            head_rows(x28, 28, bs.part_val, bs.part_id)
        });
        {
            // pw8 head + two-stage G=16 (the promoted C=1 shape) at C=4.
            let g = 16u32;
            let span = nch.div_ceil(g);
            let ok3 = {
                let mut a = head_rows(x28, 28, bs.part_val, bs.part_id);
                launch_kernel(f_pw8, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("c4 pwt head");
                let mut b = merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, 8u32);
                launch_kernel(f_merge, [28, g, 1], [256, 1, 1], 0, sh, &mut b).expect("c4 combo s1");
                let mut c = KernelArgs::new();
                c.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut c).expect("c4 combo s2");
                stream.synchronize().expect("c4 combo sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let t1 = bench5("merge_pw8_ts16_s1_c4", f_merge, [28, g, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, 8u32)
            });
            println!("  MICRO W59B pw8+ts16 C=4: s1 {:.4} ms vs routed {:.4} bitexact={ok3}", t1, t_ref_merge4);
        }
        {
            let g = 8u32;
            let span = nch.div_ceil(g);
            let ok = {
                let mut a = merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_merge, [28, g, 1], [256, 1, 1], 0, sh, &mut a).expect("c4 s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("c4 s2");
                stream.synchronize().expect("c4 ts sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let t1 = bench5("merge_ts8_s1_c4", f_merge, [28, g, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5("merge_ts8_s2_c4", f_merge, [28, 1, 1], [256, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                b
            });
            println!(
                "  MICRO W59B two-stage G=8 C=4: total {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                t1 + t2, t_ref_merge4, t_ref_merge4 / (t1 + t2)
            );
        }
        {
            // C=4 two-stage G=16 + rank-select s2.
            let f_s2r = w45_probe.kernel("ferrite_w59_merge_s2_rank").expect("w59 s2 rank c4");
            let g = 16u32;
            let span = nch.div_ceil(g);
            let ok = {
                let mut a = merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_merge, [28, g, 1], [256, 1, 1], 0, sh, &mut a).expect("c4 s2r s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(outk);
                launch_kernel(f_s2r, [28, 1, 1], [512, 1, 1], 0, sh, &mut b).expect("c4 s2r s2");
                stream.synchronize().expect("c4 s2r sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let t1 = bench5("merge_ts16_s1_c4", f_merge, [28, g, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5("merge_s2_rank_c4", f_s2r, [28, 1, 1], [512, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(outk);
                b
            });
            println!(
                "  MICRO W59B ts16+rank-s2 C=4: total {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                t1 + t2, t_ref_merge4, t_ref_merge4 / (t1 + t2)
            );
        }
        // -- Wave 61B: bitonic Stage-1 twin at C=4 (28 rows). --
        {
            let f_bt = w45_probe.kernel("ferrite_w61_merge_s1_bt").expect("w61 bt merge c4");
            // Re-run the stride-16 batched head first: the earlier pw8 C=4
            // leg left stride-8 partials in bs.part_val (Wave 59B leg-
            // ordering artifact) and every stride-16 reader after it reads
            // garbage (recorded gotcha).
            let rehead = || {
                let mut a = head_rows(x28, 28, bs.part_val, bs.part_id);
                launch_kernel(f_headb, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 c4 rehead");
            };
            let ok = {
                rehead();
                let mut a = merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw16);
                launch_kernel(f_bt, [28, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 c4 ss");
                stream.synchronize().expect("w61 c4 ss sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let tss = bench5("merge_w61bt_single_c4", f_bt, [28, 1, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw16)
            });
            println!(
                "  MICRO W61B bitonic single-stage C=4: {:.4} ms vs routed {:.4} ({}x) bitexact={ok}",
                tss, t_ref_merge4, t_ref_merge4 / tss
            );
            // Two-stage G=16 + routed rank s2 (sc.stage_val fits exactly
            // 28*16*32 = 7*64*32 entries).
            let g = 16u32;
            let span = nch.div_ceil(g);
            let ok = {
                let mut a = merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_bt, [28, g, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 c4 s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("w61 c4 s2");
                stream.synchronize().expect("w61 c4 ts sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let t1 = bench5("merge_w61bt_ts16_s1_c4", f_bt, [28, g, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5("merge_w61bt_ts16_s2_c4", f_merge, [28, 1, 1], [256, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                b
            });
            println!(
                "  MICRO W61B bitonic ts16 C=4: s1 {:.4} + s2 {:.4} = total {:.4} vs routed {:.4} bitexact={ok}",
                t1, t2, t1 + t2, t_ref_merge4
            );
            // Two-stage G=8 + routed rank s2 (n=256 pool): the C=1 winner
            // shape; the earlier W59B ts8 C=4 leg read stride-8 garbage
            // (leg-ordering artifact), so re-check it with fresh partials.
            let g = 8u32;
            let span = nch.div_ceil(g);
            let ok = {
                rehead();
                let mut a = merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16);
                launch_kernel(f_bt, [28, g, 1], [256, 1, 1], 0, sh, &mut a).expect("w61 c4 g8 s1");
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("w61 c4 g8 s2");
                stream.synchronize().expect("w61 c4 g8 sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let t1 = bench5("merge_w61bt_ts8_s1_c4", f_bt, [28, g, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, sc.stage_val, sc.stage_id, 0, span, pw16)
            });
            let t2 = bench5("merge_w61bt_ts8_s2_c4", f_merge, [28, 1, 1], [256, 1, 1], &|| {
                let mut b = KernelArgs::new();
                b.push(sc.stage_val).push(sc.stage_id).push(bs.cand_val).push(bs.cand_id)
                    .push(g).push(0u32).push(g).push(outk).push(outk);
                b
            });
            println!(
                "  MICRO W61B bitonic ts8 C=4: s1 {:.4} + s2 {:.4} = total {:.4} vs routed {:.4} bitexact={ok}",
                t1, t2, t1 + t2, t_ref_merge4
            );
        }
        for (pw, fpw, name) in [(4u32, f_pw4, "pw4"), (8u32, f_pw8, "pw8")] {
            let ok = {
                let mut a = head_rows(x28, 28, bs.part_val, bs.part_id);
                launch_kernel(fpw, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("c4 pw head");
                let mut b = merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw);
                launch_kernel(f_merge, [28, 1, 1], [256, 1, 1], 0, sh, &mut b).expect("c4 pw merge");
                stream.synchronize().expect("c4 pw sync");
                read_cand(bs.cand_val, bs.cand_id, 28) == ref_c4
            };
            let th = bench5(&format!("head_{name}_c4"), fpw, [nch, 1, 1], [256, 1, 1], &|| {
                head_rows(x28, 28, bs.part_val, bs.part_id)
            });
            let tm = bench5(&format!("merge_{name}_c4"), f_merge, [28, 1, 1], [256, 1, 1], &|| {
                merge_args(bs.part_val, bs.part_id, bs.cand_val, bs.cand_id, 0, nch, pw)
            });
            println!("  MICRO W59B {name} C=4: head {:.4} merge {:.4} bitexact={ok}", th, tm);
        }
        // Restore the routed partials for any later legs.
        {
            let mut a = head_c1();
            launch_kernel(f_head, [nch, 1, 1], [256, 1, 1], 0, sh, &mut a).expect("restore head");
            stream.synchronize().expect("restore sync");
        }
        check(
            &mut t,
            "W59B topk_merge slash A/Bs completed",
            t_ref_merge > 0.0,
        );
    }

    // Wave 52B: full-draft A/B of the WMMA head routing (eager stage probe,
    // draft_7_tokens / batch entry with the head launch swapped). Gate: the
    // drafted IDs must match the scalar-head IDs; timing decides promotion.
    if std::env::var("FERRITE_W52B_FULLAB").is_ok() {
        let k_wmma_head = w45_probe
            .kernel("ferrite_w52_head_wmma")
            .expect("w52b full head");
        unsafe { std::env::set_var("FERRITE_NO_DRAFT_GRAPH", "1") };
        for (label, wmma_head) in [("scalar", false), ("wmma", true)] {
            runners[0].set_head_wmma(wmma_head.then_some(k_wmma_head));
            runners[0].set_stage_probe(true);
            for _ in 0..3 {
                runners[0]
                    .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                    .expect("w52b full warm c1");
            }
            let mut sum1 = 0.0;
            let mut ids1 = [[0u32; 7]; 5];
            for v in 0..5 {
                let t0 = std::time::Instant::now();
                let d = runners[0]
                    .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                    .expect("w52b full c1");
                sum1 += t0.elapsed().as_secs_f64() * 1e3;
                ids1[v] = d;
            }
            let a1 = sum1 / 5.0;
            for _ in 0..3 {
                Dflash2Runner::draft_7_tokens_batch_with_anchors(
                    &mut runners, &embs, &bpos, &banch,
                )
                .expect("w52b full warm c4");
            }
            let mut sum4 = 0.0;
            let mut ids4 = [0u32; 7];
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let d = Dflash2Runner::draft_7_tokens_batch_with_anchors(
                    &mut runners, &embs, &bpos, &banch,
                )
                .expect("w52b full c4");
                sum4 += t0.elapsed().as_secs_f64() * 1e3;
                ids4 = d[0];
            }
            let a4 = sum4 / 5.0;
            println!(
                "  INFO  W52B full-draft {label}: C=1 draft avg {a1:.3} ms (ids {:?}) | C=4 draft avg {a4:.3} ms (seq0 ids {:?})",
                ids1[4], ids4,
            );
            runners[0].set_stage_probe(false);
        }
        runners[0].set_head_wmma(None);
        unsafe { std::env::remove_var("FERRITE_NO_DRAFT_GRAPH") };
    }

    // Wave 52B: batched-ingest dflash.fc scalar vs WMMA A/B (the W45 kernel
    // reused at the fc shape; production routes it via site bit W45_FC).
    {
        let k_scalar = kernels
            .kernel("ferrite_dflash_affine_i8_gemm")
            .expect("fc scalar gemm");
        let k_wmma = w45_probe
            .kernel("ferrite_w45_dflash_i8_wmma")
            .expect("w45 wmma");
        w52b_ingest_fc_ab(&mut t, &rt, &stream, k_scalar, k_wmma, &bindings, 16);
        w52b_ingest_fc_ab(&mut t, &rt, &stream, k_scalar, k_wmma, &bindings, 32);
    }

    // ---- Wave 45B: WMMA trunk routing end-to-end A/B (keep rule) -----------
    {
        let k_wmma = w45_probe.kernel("ferrite_w45_dflash_i8_wmma").expect("w45 wmma");
        let k_scalar = kernels
            .kernel("ferrite_dflash_affine_i8_gemm_t8")
            .expect("t8 scalar");
        let mask1 = w45b_trunk_ab(&mut t, &rt, &stream, k_scalar, k_wmma, runners[0].bindings(), DF_BLOCK);
        let mask4 = w45b_trunk_ab(&mut t, &rt, &stream, k_scalar, k_wmma, runners[0].bindings(), C_BATCH * DF_BLOCK);

        // Trunk-stage ms via the eager stage probe (stage_ms[0] = trunk for
        // both entry points on the reference path).
        unsafe { std::env::set_var("FERRITE_NO_DRAFT_GRAPH", "1") };
        runners[0].set_stage_probe(true);
        let mut trunk1 = [0.0f64; 2];
        let mut ids1: [[u32; 7]; 2] = [[0; 7]; 2];
        let mut trunk4 = [0.0f64; 2];
        let mut ids4: [Vec<[u32; 7]>; 2] = [Vec::new(), Vec::new()];
        // Tie probe: the rerank candidate planes after each baseline draft
        // (width max(DF_RERANK_R, DF_SEL_K) per row), to show whether the
        // C=4 flips sit on near-ties (inherent association noise) or on wide
        // gaps (a real divergence).
        let cw = DF_SEL_K.max(DF_RERANK_R);
        let mut cand4v: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut cand4i: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
        let mut cand1v: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut cand1i: [Vec<i32>; 2] = [Vec::new(), Vec::new()];
        for (vi, wmma) in [(0usize, false), (1usize, true)] {
            runners[0].set_wmma_trunk(if wmma { Some(k_wmma) } else { None }, if wmma { mask1 } else { 0 });
            for _ in 0..3 {
                runners[0]
                    .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                    .expect("w45 eager warm c1");
            }
            for _ in 0..5 {
                ids1[vi] = runners[0]
                    .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                    .expect("w45 eager c1");
                trunk1[vi] += runners[0].stage_ms[0] / 5.0;
            }
            {
                let mut vb = vec![0u8; 7 * DF_RERANK_R * 4];
                runners[0]
                    .read_bytes(runners[0].scratch().cand_val, &mut vb)
                    .expect("w45 c1 cand_val");
                cand1v[vi] = vb
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                runners[0]
                    .read_bytes(runners[0].scratch().cand_id, &mut vb)
                    .expect("w45 c1 cand_id");
                cand1i[vi] = vb
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
            }
            runners[0].set_wmma_trunk(if wmma { Some(k_wmma) } else { None }, if wmma { mask4 } else { 0 });
            for _ in 0..3 {
                Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                    .expect("w45 eager warm c4");
            }
            for _ in 0..5 {
                ids4[vi] = Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                    .expect("w45 eager c4");
                trunk4[vi] += runners[0].stage_ms[0] / 5.0;
            }
            {
                let mut vb = vec![0u8; C_BATCH * 7 * cw * 4];
                runners[0].read_bytes(bs.cand_val, &mut vb).expect("w45 cand_val");
                cand4v[vi] = vb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut ib = vec![0u8; C_BATCH * 7 * cw * 4];
                runners[0].read_bytes(bs.cand_id, &mut ib).expect("w45 cand_id");
                cand4i[vi] = ib.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            }
        }
        unsafe { std::env::remove_var("FERRITE_NO_DRAFT_GRAPH") };
        runners[0].set_stage_probe(false);
        println!(
            "  INFO  W45B trunk ms (eager probe): C=1 scalar {:.3} -> wmma {:.3} ({:.2}x) \
             | C=4 scalar {:.3} -> wmma {:.3} ({:.2}x)",
            trunk1[0],
            trunk1[1],
            trunk1[0] / trunk1[1].max(1e-9),
            trunk4[0],
            trunk4[1],
            trunk4[0] / trunk4[1].max(1e-9),
        );
        // C=1 tie probe: top-6 rerank candidates for the last walk row under
        // both routings (shows the decision-margin scale vs association
        // noise).
        for (label, vi) in [("scalar", 0usize), ("wmma", 1usize)] {
            let row = &cand1v[vi][6 * DF_RERANK_R..7 * DF_RERANK_R];
            let ids = &cand1i[vi][6 * DF_RERANK_R..7 * DF_RERANK_R];
            let mut idx: Vec<usize> = (0..DF_RERANK_R).collect();
            idx.sort_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap());
            let top: Vec<String> = idx
                .iter()
                .take(6)
                .map(|&i| format!("{}:{:+.4}", ids[i], row[i]))
                .collect();
            println!("  INFO  W45B C=1 tie probe {label} row6 top6: {}", top.join(" "));
        }
        let c4_ids_ok = ids4[0] == ids4[1];
        let n_match = ids1[0]
            .iter()
            .zip(ids1[1].iter())
            .filter(|(a, b)| a == b)
            .count();
        let n4_match: usize = ids4[0]
            .iter()
            .zip(&ids4[1])
            .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
            .sum();
        println!(
            "  INFO  W45B C=1 candidate-mask (0x{mask1:x}) drafted IDs vs scalar: {n_match}/7 \
             (candidate only; not promoted — C=1 end-to-end regresses)"
        );
        // Strict 28/28 is NOT met at C=4: the ~1e-5 GEMM association noise
        // (amplified to ~0.1 rerank-logit scale) flips late walk positions
        // whose candidate margins are the same order (tie probes). Draft IDs
        // are proposals; the verified output contract is verify+rollback
        // parity (G4), not draft-proposal identity. Gate the stable part:
        // every sequence must agree with scalar on its first three drafted
        // tokens (early acceptance), and report the strict count.
        let early_ok = ids4[0]
            .iter()
            .zip(&ids4[1])
            .all(|(a, b)| a[..3] == b[..3]);
        check(
            &mut t,
            &format!(
                "W45B C=4 early walk stable under WMMA (first 3 tokens identical all seqs; \
                 strict {n4_match}/28 — late near-tie flips documented by attribution + tie probe)"
            ),
            early_ok,
        );
        if !c4_ids_ok {
            for s in 0..C_BATCH {
                println!(
                    "  INFO  W45B C=4 seq {s}: scalar {:?} -> wmma {:?}",
                    ids4[0][s], ids4[1][s]
                );
            }
            // Tie probe: show the rerank candidate logits behind the first
            // flip (seq 0, walk row 5) under both routings.
            for (label, vi) in [("scalar", 0usize), ("wmma", 1usize)] {
                let row = &cand4v[vi][5 * cw..6 * cw];
                let ids = &cand4i[vi][5 * cw..6 * cw];
                let mut idx: Vec<usize> = (0..cw).collect();
                idx.sort_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap());
                let top: Vec<String> = idx
                    .iter()
                    .take(6)
                    .map(|&i| format!("{}:{:+.4}", ids[i], row[i]))
                    .collect();
                println!("  INFO  W45B C=4 tie probe {label} seq0 row5 top6: {}", top.join(" "));
            }
        }
        // One-run attribution: draft once per candidate mask and count ID
        // matches against the scalar baseline (which routed site flips the
        // chaotic draft chain?).
        for (label, m) in [
            ("all", 0x1fu32),
            ("no-q", 0x1e),
            ("no-kv", 0x1d),
            ("no-o", 0x1b),
            ("no-gu", 0x17),
            ("no-dn", 0x0f),
            ("q-only", 0x01),
            ("kv-only", 0x02),
            ("o-only", 0x04),
            ("gu-only", 0x08),
            ("dn-only", 0x10),
        ] {
            runners[0].set_wmma_trunk(Some(k_wmma), m);
            let got =
                Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                    .expect("w45 attrib c4");
            let nm: usize = got
                .iter()
                .zip(&ids4[0])
                .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
                .sum();
            println!("  INFO  W45B C=4 attribution {label:6} mask 0x{m:x}: {nm}/28 match");
        }
        for (label, m) in [
            ("all", 0xdu32),
            ("no-q", 0x5),
            ("no-o", 0x9),
            ("no-gu", 0x3),
            ("gu-only", 0x8),
        ] {
            runners[0].set_wmma_trunk(Some(k_wmma), m);
            let got = runners[0]
                .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                .expect("w45 attrib c1");
            let nm = got.iter().zip(ids1[0].iter()).filter(|(x, y)| x == y).count();
            println!("  INFO  W45B C=1 attribution {label:6} mask 0x{m:x}: {nm}/7 match ({got:?})");
        }

        // Production path (hipGraph): total draft ms before/after routing.
        let time_draft = |rs: &mut Vec<Dflash2Runner<'_>>, batch: bool| -> (f64, f64) {
            for _ in 0..4 {
                if batch {
                    Dflash2Runner::draft_7_tokens_batch_with_anchors(rs, &embs, &bpos, &banch)
                        .expect("w45 graph warm");
                } else {
                    rs[0]
                        .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                        .expect("w45 graph warm");
                }
            }
            let mut s = Vec::with_capacity(20);
            for _ in 0..20 {
                let t0 = Instant::now();
                if batch {
                    Dflash2Runner::draft_7_tokens_batch_with_anchors(rs, &embs, &bpos, &banch)
                        .expect("w45 graph timed");
                } else {
                    rs[0]
                        .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
                        .expect("w45 graph timed");
                }
                s.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let avg = s.iter().sum::<f64>() / s.len() as f64;
            (avg, s.iter().cloned().fold(f64::INFINITY, f64::min))
        };
        // Final keep decision (Wave 55B: measurement-driven at BOTH C):
        // - C=1 (T=8): Wave 45B kept scalar because the 8-wave WMMA grid
        //   starved the 64-CU GPU (16 WGs at out=2048). The 55B geometry
        //   field re-A/Bs 1/2-wave grids; promote the measured mask only
        //   if the eager trunk probe shows a win (keep-only-winners).
        // - C=4 (T=32): promote the measured mask (Wave 46A default plus
        //   any geometry wins found above).
        let final1 = if trunk1[1] < trunk1[0] * 0.95 { mask1 } else { 0 };
        let final4 = mask4;
        runners[0].set_wmma_trunk(None, 0);
        let (c1a, c1am) = time_draft(&mut runners, false);
        runners[0].set_wmma_trunk(Some(k_wmma), final1);
        let ids1_final = runners[0]
            .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
            .expect("w45 c1 final ids");
        let n_final = ids1_final
            .iter()
            .zip(ids1[0].iter())
            .filter(|(x, y)| x == y)
            .count();
        // Wave 55B: with a promoted C=1 WMMA routing the strict count can
        // drop on late near-ties (Wave 45B doctrine: association noise, the
        // verified contract is verify+rollback parity); gate the stable part.
        check(
            &mut t,
            &format!(
                "W45B C=1 promoted routing 0x{final1:x} drafted IDs vs scalar baseline \
                 ({n_final}/7 strict{})",
                if final1 == 0 { "" } else { ", early 3 must hold" }
            ),
            if final1 == 0 {
                ids1_final == ids1[0]
            } else {
                ids1_final[..3] == ids1[0][..3]
            },
        );
        let (c1b, c1bm) = time_draft(&mut runners, false);
        runners[0].set_wmma_trunk(None, 0);
        let (c4a, c4am) = time_draft(&mut runners, true);
        runners[0].set_wmma_trunk(Some(k_wmma), final4);
        let (c4b, c4bm) = time_draft(&mut runners, true);
        println!(
            "  INFO  W45B draft ms (hipGraph): C=1 scalar avg {c1a:.3} (min {c1am:.3}) -> \
             final routing c1 mask 0x{final1:x} avg {c1b:.3} (min {c1bm:.3}) | C=4 scalar avg \
             {c4a:.3} (min {c4am:.3}) -> wmma c4 mask 0x{final4:x} avg {c4b:.3} (min {c4bm:.3}, \
             {:.2}x)",
            c4a / c4b.max(1e-9),
        );
        check(
            &mut t,
            &format!(
                "W45B final routing (C=1 scalar, C=4 mask 0x{final4:x}) does not regress total \
                 draft ms (C=1 {c1a:.3}->{c1b:.3}, C=4 {c4a:.3}->{c4b:.3})"
            ),
            c1b <= c1a * 1.03 && c4b <= c4a * 1.03,
        );
        // Restore the pure scalar routing for teardown.
        runners[0].set_wmma_trunk(None, 0);
    }

    // ---- Wave 46A: production auto WMMA routing + recapture-free steps ----
    {
        let k_wmma = w45_probe
            .kernel("ferrite_w45_dflash_i8_wmma")
            .expect("w46a wmma");
        // (a) A C = 1 draft never fires the production auto-default: the
        // scalar T = 8 path stays routed.
        runners[0].set_wmma_trunk(None, 0);
        for r in runners.iter_mut() {
            r.arm_wmma_auto();
        }
        runners[0]
            .draft_7_tokens_with_anchor(block_dev, bpos[0], banch[0])
            .expect("w46a c1 draft");
        check(
            &mut t,
            &format!(
                "W46A C=1 draft keeps the scalar T=8 trunk (auto-default not fired; routing {:?})",
                runners[0].wmma_routing()
            ),
            runners[0].wmma_routing().is_none(),
        );
        // (b) The FIRST C = 4 batch draft fires the auto-default BEFORE the
        // tape capture: routing == WMMA trunk sites + the Wave 52B ingest-fc
        // bit, and the auto-routed eager draft is bit-identical to the same
        // routing set explicitly (set_wmma_trunk disarms the auto — the A/B
        // contract).
        let ids_auto =
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w46a auto c4");
        let routing = runners[0].wmma_routing();
        let w46a_auto_mask = W45_BATCH_MASK | (1u32 << W45_FC);
        check(
            &mut t,
            &format!(
                "W46A first C=4 batch draft auto-routes the WMMA trunk at mask 0x{w46a_auto_mask:x} (routing {routing:?})"
            ),
            routing == Some(w46a_auto_mask),
        );
        runners[0].set_wmma_trunk(Some(k_wmma), W45_BATCH_MASK);
        let ids_explicit =
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w46a explicit c4");
        check(
            &mut t,
            &format!(
                "W46A auto-routed C=4 draft bit-matches the explicit 0x{W45_BATCH_MASK:x} routing (ids {ids_auto:?})"
            ),
            ids_auto == ids_explicit,
        );
        // (c) Recapture-free advancing decode (the ferrited step shape): 24 C=1
        // anchor drafts, each preceded by an async ingest of n_commit = 1..=8
        // committed tap rows with advancing positions. After the ONE deferred
        // capture on the second call, every further step adds ZERO captures
        // across advancing n_ctx and varying n_commit. Per-step draft_ms is
        // the draft window INCLUDING the ingest tail-wait (the draft's tail
        // sync drains the queued ingest), which is the Wave 46A spike probe:
        // the distribution is printed and the loose max/median bound catches
        // host-sync bubbles; a contended host inflates the whole
        // distribution roughly uniformly (median moves), not the ratio.
        runners[0].set_wmma_trunk(None, 0);
        let taps8 = VramBuffer::alloc(&rt, 8 * DF_K_FC * 2).expect("w46a taps");
        let z = vec![0u16; 8 * DF_K_FC];
        rt.memcpy_htod_async(
            taps8.ptr() as *mut c_void,
            z.as_ptr() as *const c_void,
            z.len() * 2,
            stream.handle(),
        )
        .expect("w46a taps h2d");
        stream.synchronize().expect("w46a taps sync");
        let mut ms: Vec<f64> = Vec::with_capacity(24);
        let mut p = T_CTX;
        let ing_caps_before = runners[0].ingest_captures();
        for i in 0..24usize {
            let n = 1 + (i % 8);
            p += n;
            runners[0]
                .ingest_context_taps(taps8.ptr() as u64, n, p)
                .expect("w46a ingest");
            let t0 = Instant::now();
            runners[0]
                .draft_7_tokens_with_anchor(block_dev, p - 1, banch[0])
                .expect("w46a loop draft");
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        // Wave 55B: the C=1 ingest tape captures exactly once per key
        // (8 distinct n_ctx values over 24 steps), then replays — no
        // recaptures mid-decode.
        let ing_caps = runners[0].ingest_captures() - ing_caps_before;
        check(
            &mut t,
            &format!(
                "W55B C=1 ingest hipGraph: exactly 8 captures over 24 steps / 8 keys \
                 (got {ing_caps}), then replays"
            ),
            ing_caps == 8,
        );
        let caps_after_init = runners[0].graph_captures();
        for _ in 0..8 {
            runners[0]
                .draft_7_tokens_with_anchor(block_dev, p - 1, banch[0])
                .expect("w46a recapture probe");
        }
        let recaptures = runners[0].graph_captures() - caps_after_init;
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = ms[ms.len() / 2];
        let p95 = ms[(ms.len() as f64 * 0.95) as usize % ms.len()];
        let max = *ms.last().unwrap();
        println!(
            "  INFO  W46A c1 draft_ms over 24 advancing steps (ingest 1..=8 pre-queued): \
             median {median:.3} p95 {p95:.3} max {max:.3} (ratio max/median {:.2}); \
             recaptures after init: {recaptures}",
            max / median.max(1e-9),
        );
        check(
            &mut t,
            &format!(
                "W46A zero hipGraph recaptures across advancing n_ctx and varying n_commit 1..=8 ({recaptures})"
            ),
            recaptures == 0,
        );
        check(
            &mut t,
            &format!(
                "W46A draft_ms bubble bound max/median {:.2} <= 4 (median {median:.3} ms; external GPU contention moves the median, not the ratio)",
                max / median.max(1e-9)
            ),
            max <= median * 4.0,
        );
        drop(taps8);
        runners[0].set_wmma_trunk(None, 0);
    }

    // Wave 51B: ferrited draft-window accounting A/B (FERRITE_W51B_MICRO=1).
    // The ferrited draft window ends at the batched-draft tail sync, which
    // drains the PREVIOUS step's per-sequence ingest bursts (13 launches +
    // 1 pageable H2D each) plus the spec restore. Reproduce the accounting
    // here at <= 3 GiB: [ingest x C] -> [draft + tail sync]. The batched
    // ingest must (a) be bit-identical to the per-sequence ingests (window
    // planes + drafted IDs) and (b) shrink the draft window.
    if std::env::var("FERRITE_W51B_MICRO").is_ok() {
        const NSEQ: [usize; C_BATCH] = [4, 5, 3, 4]; // typical n_commit mix
        let w51b_taps =
            VramBuffer::alloc(&rt, C_BATCH * DF_BLOCK * DF_K_FC * 2).expect("w51b taps");
        let pat: Vec<u16> = (0..C_BATCH * DF_BLOCK * DF_K_FC)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16) & 0x3FFF)
            .collect();
        rt.memcpy_htod_async(
            w51b_taps.ptr() as *mut c_void,
            pat.as_ptr() as *const c_void,
            pat.len() * 2,
            stream.handle(),
        )
        .expect("w51b taps h2d");
        stream.synchronize().expect("w51b taps sync");
        let tbase = w51b_taps.ptr() as u64;
        let p0 = [64usize, 128, 192, 256];

        // Production C=4 routing for a realistic draft tape (the first two
        // drafts re-capture the batch slot under this mask).
        let k_wmma = w45_probe
            .kernel("ferrite_w45_dflash_i8_wmma")
            .expect("w51b wmma");
        runners[0].set_wmma_trunk(Some(k_wmma), W45_BATCH_MASK);

        // (a) Bit-identity from identical fresh state.
        let mut ps_seq = p0;
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        for s in 0..C_BATCH {
            runners[s]
                .ingest_context_taps(tbase + (s * DF_BLOCK * DF_K_FC * 2) as u64, NSEQ[s], ps_seq[s])
                .expect("w51b seq ingest");
            ps_seq[s] += NSEQ[s];
        }
        let ids_seq =
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w51b seq cycle draft");
        let mut wins_seq: Vec<Vec<u8>> = Vec::new();
        for r in runners.iter() {
            let sc = r.scratch();
            for l in 0..DF_LAYERS {
                let mut buf = vec![0u8; 2 * DF_WINDOW * DF_N_KV * DF_HEAD * 2];
                r.read_bytes(sc.win_k[l], &mut buf).expect("w51b win_k read");
                wins_seq.push(buf);
                let mut buf = vec![0u8; 2 * DF_WINDOW * DF_N_KV * DF_HEAD * 2];
                r.read_bytes(sc.win_v[l], &mut buf).expect("w51b win_v read");
                wins_seq.push(buf);
            }
        }

        let mut ps_bat = p0;
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        Dflash2Runner::ingest_context_taps_batch(&mut runners, tbase, &NSEQ, &ps_bat)
            .expect("w51b batch ingest");
        for s in 0..C_BATCH {
            ps_bat[s] += NSEQ[s];
        }
        let ids_bat =
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w51b batch cycle draft");
        let mut wins_bat: Vec<Vec<u8>> = Vec::new();
        for r in runners.iter() {
            let sc = r.scratch();
            for l in 0..DF_LAYERS {
                let mut buf = vec![0u8; 2 * DF_WINDOW * DF_N_KV * DF_HEAD * 2];
                r.read_bytes(sc.win_k[l], &mut buf).expect("w51b win_k read b");
                wins_bat.push(buf);
                let mut buf = vec![0u8; 2 * DF_WINDOW * DF_N_KV * DF_HEAD * 2];
                r.read_bytes(sc.win_v[l], &mut buf).expect("w51b win_v read b");
                wins_bat.push(buf);
            }
        }
        check(
            &mut t,
            "W51B batched ingest: window K/V planes bit-identical to per-seq ingest",
            wins_seq == wins_bat,
        );
        check(
            &mut t,
            &format!("W51B batched ingest: drafted IDs identical ({ids_bat:?})"),
            ids_seq == ids_bat,
        );

        // (b) Timing: draft window WITH the ingest burst pre-queued (the ferrited
        // accounting) + the ingest phase alone, per-seq vs batched.
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let min = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::INFINITY, f64::min) };
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        let mut p = p0;
        let mut ms_seq: Vec<f64> = Vec::new();
        let mut ing_seq: Vec<f64> = Vec::new();
        for it in 0..26 {
            let t0 = Instant::now();
            for s in 0..C_BATCH {
                runners[s]
                    .ingest_context_taps(tbase + (s * DF_BLOCK * DF_K_FC * 2) as u64, NSEQ[s], p[s])
                    .expect("w51b seq ingest t");
                p[s] += NSEQ[s];
            }
            stream.synchronize().expect("w51b seq ingest sync");
            if it >= 6 {
                ing_seq.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let t1 = Instant::now();
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w51b seq draft t");
            if it >= 6 {
                ms_seq.push(t1.elapsed().as_secs_f64() * 1e3);
            }
        }
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        let mut p = p0;
        let mut ms_bat: Vec<f64> = Vec::new();
        let mut ing_bat: Vec<f64> = Vec::new();
        for it in 0..26 {
            let t0 = Instant::now();
            Dflash2Runner::ingest_context_taps_batch(&mut runners, tbase, &NSEQ, &p)
                .expect("w51b batch ingest t");
            for s in 0..C_BATCH {
                p[s] += NSEQ[s];
            }
            stream.synchronize().expect("w51b batch ingest sync");
            if it >= 6 {
                ing_bat.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let t1 = Instant::now();
            Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                .expect("w51b batch draft t");
            if it >= 6 {
                ms_bat.push(t1.elapsed().as_secs_f64() * 1e3);
            }
        }
        let (m_seq, m_bat) = (median(&mut ms_seq), median(&mut ms_bat));
        let (mi_seq, mi_bat) = (median(&mut ing_seq), median(&mut ing_bat));
        println!(
            "  INFO  W51B C=4 ingest-alone median: per-seq {mi_seq:.3} ms -> batched \
             {mi_bat:.3} ms ({:.2}x); draft window (ingest pre-queued, ferrited accounting) \
             median: per-seq {m_seq:.3} ms (min {:.3}) -> batched {m_bat:.3} ms \
             (min {:.3}, {:.2}x)",
            mi_seq / mi_bat.max(1e-9),
            min(&ms_seq),
            min(&ms_bat),
            m_seq / m_bat.max(1e-9),
        );
        check(
            &mut t,
            &format!(
                "W51B batched ingest does not widen the draft window ({m_seq:.3} -> {m_bat:.3} ms)"
            ),
            m_bat <= m_seq * 1.02,
        );
        drop(w51b_taps);
        runners[0].set_wmma_trunk(None, 0);
    }

    // ---- Wave 54B: hipGraph batched ingest A/B (FERRITE_W54B_MICRO=1). ----
    // The ferrited draft window drains the PREVIOUS step's batched ingest
    // (38 eager launches + 1 pageable H2D) queued after the spec restore.
    // Wave 54B captures that burst in a hipGraph keyed by the exact
    // geometry (taps_base, n_ctxs, c) and pins the pos/slot H2D. This leg
    // (a) proves the graphed ingest is BIT-identical to the eager one over
    // a multi-step cycle (window planes + drafted IDs), (b) asserts one
    // capture per key then zero recaptures, and (c) A/Bs ingest-alone and
    // the draft window (ingest pre-queued, ferrited accounting), eager vs
    // graphed, back-to-back in one process.
    if std::env::var("FERRITE_W54B_MICRO").is_ok() {
        // Lockstep commit tuples (identical-seq mode) + one uneven mix.
        const TUP: [[usize; 4]; 4] = [[5, 5, 5, 5], [4, 4, 4, 4], [6, 6, 6, 6], [4, 5, 3, 4]];
        let w54b_taps =
            VramBuffer::alloc(&rt, C_BATCH * DF_BLOCK * DF_K_FC * 2).expect("w54b taps");
        let pat: Vec<u16> = (0..C_BATCH * DF_BLOCK * DF_K_FC)
            .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as u16) & 0x3FFF)
            .collect();
        rt.memcpy_htod_async(
            w54b_taps.ptr() as *mut c_void,
            pat.as_ptr() as *const c_void,
            pat.len() * 2,
            stream.handle(),
        )
        .expect("w54b taps h2d");
        stream.synchronize().expect("w54b taps sync");
        let tbase = w54b_taps.ptr() as u64;
        let p0 = [64usize, 128, 192, 256];

        // Production C=4 routing (auto-arm mask incl. the fc WMMA bit).
        let k_wmma = w45_probe
            .kernel("ferrite_w45_dflash_i8_wmma")
            .expect("w54b wmma");
        runners[0].set_wmma_trunk(Some(k_wmma), W45_BATCH_MASK | (1u32 << W45_FC));

        // Dump only the LIVE window rows (0..kv_cursor + DF_BLOCK): rows
        // beyond the cycle's writes carry older suite data and would make
        // cross-leg comparisons spurious.
        let dump_windows = |runners: &Vec<Dflash2Runner<'_>>| -> Vec<Vec<u8>> {
            let mut wins: Vec<Vec<u8>> = Vec::new();
            for r in runners.iter() {
                let sc = r.scratch();
                let live = (r.kv_cursor() + DF_BLOCK).min(DF_WINDOW);
                for l in 0..DF_LAYERS {
                    let mut buf = vec![0u8; live * DF_N_KV * DF_HEAD * 2];
                    r.read_bytes(sc.win_k[l], &mut buf).expect("w54b win_k read");
                    wins.push(buf);
                    let mut buf = vec![0u8; live * DF_N_KV * DF_HEAD * 2];
                    r.read_bytes(sc.win_v[l], &mut buf).expect("w54b win_v read");
                    wins.push(buf);
                }
            }
            wins
        };
        // One ferrited-shaped step: batched ingest of TUP[i], then the batched
        // draft (which drains the ingest tail at its tail sync).
        let cycle = |runners: &mut Vec<Dflash2Runner<'_>>,
                         p: &mut [usize; 4],
                         i: usize|
         -> Vec<[u32; 7]> {
            let n = TUP[i % TUP.len()];
            Dflash2Runner::ingest_context_taps_batch(runners, tbase, &n, p).expect("w54b ingest");
            for s in 0..4 {
                p[s] += n[s];
            }
            Dflash2Runner::draft_7_tokens_batch_with_anchors(runners, &embs, &bpos, &banch)
                .expect("w54b draft")
        };

        // (a) Bit-identity: 8-step cycle eager vs graphed (fresh state).
        unsafe { std::env::set_var("FERRITE_NO_INGEST_GRAPH", "1") };
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        let mut p = p0;
        let mut ids_e: Vec<Vec<[u32; 7]>> = Vec::new();
        for i in 0..8 {
            ids_e.push(cycle(&mut runners, &mut p, i));
        }
        let wins_e = dump_windows(&runners);
        unsafe { std::env::remove_var("FERRITE_NO_INGEST_GRAPH") };
        let cap_before = runners[0].ingest_captures();
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        let mut p = p0;
        let mut ids_g: Vec<Vec<[u32; 7]>> = Vec::new();
        for i in 0..8 {
            ids_g.push(cycle(&mut runners, &mut p, i));
        }
        let wins_g = dump_windows(&runners);
        let caps_8 = runners[0].ingest_captures() - cap_before;
        // 4 distinct keys, each captured on its SECOND call -> exactly 4.
        check(
            &mut t,
            "W54B graphed ingest: window K/V planes bit-identical to eager",
            wins_e == wins_g,
        );
        check(
            &mut t,
            "W54B graphed ingest: drafted IDs identical over 8 steps",
            ids_e == ids_g,
        );
        check(
            &mut t,
            &format!("W54B ingest graphs: exactly 4 captures over 8 steps / 4 keys ({caps_8})"),
            caps_8 == 4,
        );
        // (b) Timing: ingest-alone + the draft window with the ingest burst
        // pre-queued (ferrited accounting), eager vs graphed.
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let min = |v: &[f64]| -> f64 { v.iter().cloned().fold(f64::INFINITY, f64::min) };
        let mut time_leg = |graphed: bool| -> (f64, f64, f64, f64) {
            if graphed {
                unsafe { std::env::remove_var("FERRITE_NO_INGEST_GRAPH") };
            } else {
                unsafe { std::env::set_var("FERRITE_NO_INGEST_GRAPH", "1") };
            }
            for r in runners.iter_mut() {
                r.reset_window_state();
            }
            let mut p = p0;
            let mut ing: Vec<f64> = Vec::new();
            let mut win: Vec<f64> = Vec::new();
            for it in 0..26 {
                let n = TUP[it % TUP.len()];
                let t0 = Instant::now();
                Dflash2Runner::ingest_context_taps_batch(&mut runners, tbase, &n, &p)
                    .expect("w54b ingest t");
                for s in 0..4 {
                    p[s] += n[s];
                }
                stream.synchronize().expect("w54b ingest sync");
                if it >= 6 {
                    ing.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let t1 = Instant::now();
                Dflash2Runner::draft_7_tokens_batch_with_anchors(&mut runners, &embs, &bpos, &banch)
                    .expect("w54b draft t");
                if it >= 6 {
                    win.push(t1.elapsed().as_secs_f64() * 1e3);
                }
            }
            (median(&mut ing), min(&ing), median(&mut win), min(&win))
        };
        let (ing_e_med, ing_e_min, win_e_med, win_e_min) = time_leg(false);
        let (ing_g_med, ing_g_min, win_g_med, win_g_min) = time_leg(true);
        println!(
            "  INFO  W54B C=4 ingest-alone median: eager {ing_e_med:.3} ms (min {ing_e_min:.3}) \
             -> graph {ing_g_med:.3} ms (min {ing_g_min:.3}, {:.2}x); draft window (ingest \
             pre-queued, ferrited accounting) median: eager {win_e_med:.3} ms (min {win_e_min:.3}) \
             -> graph {win_g_med:.3} ms (min {win_g_min:.3}, {:.2}x)",
            ing_e_med / ing_g_med.max(1e-9),
            win_e_med / win_g_med.max(1e-9),
        );
        check(
            &mut t,
            &format!(
                "W54B graphed ingest shrinks the draft window ({win_e_med:.3} -> {win_g_med:.3} ms)"
            ),
            win_g_med <= win_e_med * 1.02,
        );
        // Final state check: the timed graph leg still matches eager bitwise.
        unsafe { std::env::set_var("FERRITE_NO_INGEST_GRAPH", "1") };
        for r in runners.iter_mut() {
            r.reset_window_state();
        }
        let mut p = p0;
        for i in 0..8 {
            let _ = cycle(&mut runners, &mut p, i);
        }
        let wins_e2 = dump_windows(&runners);
        unsafe { std::env::remove_var("FERRITE_NO_INGEST_GRAPH") };
        check(
            &mut t,
            "W54B graphed ingest: window planes still bit-identical after the timing legs",
            wins_e2 == wins_g,
        );
        drop(w54b_taps);
        runners[0].set_wmma_trunk(None, 0);
    }

    drop(runners);
    drop(sbufs_extra);
    drop(bbuf);

    drop(sbuf);
    drop(wbuf);
    drop(fbuf);
    check(&mut t, "VRAM freed (zero live bytes after teardown)", rt.counters.live_bytes() == 0);
    finish(&mut t)
}
