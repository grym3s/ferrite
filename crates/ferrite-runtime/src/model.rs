//! `Qwen4ModelConfig` derived from a `.rad` v2 container, the 40-layer
//! `LayerKind::{Gdn, Qsa}` schedule, and `cpu_ref_layer_step` — the
//! synthetic single-layer CPU reference that is the numerical parity oracle
//! for the HC-read / RMSNorm / FWHT-128 / GDN delta-rule / HC-write chain.

use ferrite_weights::{RadContainer, RadKvValue, fwht_128_inplace};
use serde::Serialize;

/// Trunk layer block kind. Qwen4-35B-A3B schedule: layers `3, 7, 11, ...,
/// 39` (i.e. `layer % 4 == 3`) are [`LayerKind::Qsa`] (10 paged sparse
/// attention layers); the other 30 layers are [`LayerKind::Gdn`] (Gated
/// DeltaNet recurrent layers). Layer 1 carries the PLE injection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum LayerKind {
    /// Gated DeltaNet recurrent layer (K=128/V=128, ping-pong state planes).
    Gdn,
    /// Qwen Sparse Attention paged layer (head_dim 256, GQA 8, i8 KV pages).
    Qsa,
}

/// Qwen4-35B-A3B model geometry for the runtime planners.
///
/// `from_rad` reads the `.rad` metadata keys (`n_layers`, `n_embd`,
/// `n_head`, `n_head_kv`, `head_dim`, `n_expert`, `n_expert_used`,
/// `text_config.hc_count`, `text_config.linear_num_key_heads`,
/// `text_config.linear_num_value_heads`, `rope_theta`) and falls back to
/// the pinned Qwen4-35B-A3B values when a key is absent (the production
/// container carries the first seven; the `text_config.*` keys are
/// optional).
#[derive(Clone, Debug, Serialize)]
pub struct Qwen4ModelConfig {
    /// Trunk layer count (40).
    pub n_layers: usize,
    /// Model hidden size / embeddings (2048).
    pub hidden_size: usize,
    /// QSA query heads (16).
    pub n_heads: usize,
    /// QSA KV heads (2, GQA 8).
    pub n_kv_heads: usize,
    /// QSA head dimension (256).
    pub head_dim: usize,
    /// Hyper-connection residual branches (4).
    pub hc_count: usize,
    /// Routed MoE experts (256).
    pub n_experts: usize,
    /// Experts activated per token (top-8).
    pub experts_top_k: usize,
    /// GDN K heads; the kernel pairs `k_head = v_head % n_k_heads`.
    pub n_k_heads: usize,
    /// GDN V heads.
    pub n_v_heads: usize,
    /// Layer index carrying the PLE Layer-2 injection (1).
    pub ple_layer: usize,
    /// DFlash2 drafter depth (5 when the container has DFlash2, else 0).
    pub dflash2_layers: usize,
    /// Vocabulary size (248,077).
    pub vocab_size: usize,
    /// NeoX RoPE base theta. The live `.rad` carries `rope_theta` as a
    /// `RAD_KV_F64` Float (1.0e7) and the string
    /// `text_config.rope_parameters.rope_theta` ("10000000"); the exact
    /// RoPE table builder consumes this value (Wave 24B). Pinned default:
    /// 1.0e7 (the parity binary's `ROPE_THETA` twin).
    pub rope_theta: f32,
}

impl Qwen4ModelConfig {
    /// Pinned Qwen4-35B-A3B geometry (the `from_rad` fallback values).
    pub fn qwen4_35b_a3b() -> Self {
        Self {
            n_layers: 40,
            hidden_size: 2048,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            hc_count: 4,
            n_experts: 256,
            experts_top_k: 8,
            n_k_heads: 16,
            n_v_heads: 16,
            ple_layer: 1,
            dflash2_layers: 5,
            vocab_size: 248_077,
            rope_theta: 1.0e7,
        }
    }

    /// Derive the config from a `.rad` v2 container, falling back to the
    /// pinned Qwen4-35B-A3B values for absent metadata keys.
    ///
    /// Wave 20: the live container stores the `text_config.*` numbers as
    /// STRINGS (`text_config.linear_num_value_heads = "32"`), which
    /// `meta_int` skips — the old int-only read silently kept the pinned
    /// `n_v_heads = 16` while the recurrent kernel ran 32 V heads and
    /// overflowed the 1 MiB `gdn_state_pong` plane. A string value that
    /// parses as a positive integer is honored here.
    pub fn from_rad(rad: &RadContainer) -> Self {
        let mut cfg = Self::qwen4_35b_a3b();
        let meta = rad.metadata();
        let set = |slot: &mut usize, key: &str| {
            let from_str = match meta.get(key) {
                Some(RadKvValue::Str(s)) => s.trim().parse::<i64>().ok(),
                _ => None,
            };
            if let Some(v) = rad.meta_int(key).or(from_str) {
                if v > 0 {
                    *slot = v as usize;
                }
            }
        };
        set(&mut cfg.n_layers, "n_layers");
        set(&mut cfg.hidden_size, "n_embd");
        set(&mut cfg.n_heads, "n_head");
        set(&mut cfg.n_kv_heads, "n_head_kv");
        set(&mut cfg.head_dim, "head_dim");
        set(&mut cfg.hc_count, "text_config.hc_count");
        set(&mut cfg.n_experts, "n_expert");
        set(&mut cfg.experts_top_k, "n_expert_used");
        set(&mut cfg.n_k_heads, "text_config.linear_num_key_heads");
        set(&mut cfg.n_v_heads, "text_config.linear_num_value_heads");
        // Wave 24B: rope_theta — RAD_KV_F64 Float first, then the string
        // fallbacks (the live container carries both spellings). First
        // positive value wins; absent keeps the pinned 1.0e7.
        for key in [
            "rope_theta",
            "text_config.rope_parameters.rope_theta",
            "text_config.rope_theta",
        ] {
            let v = match meta.get(key) {
                Some(RadKvValue::Float(f)) => Some(*f),
                Some(RadKvValue::Str(s)) => s.trim().parse::<f64>().ok(),
                _ => None,
            };
            if let Some(v) = v {
                if v > 0.0 {
                    cfg.rope_theta = v as f32;
                    break;
                }
            }
        }
        if rad.has_dflash2() {
            cfg.dflash2_layers = 5;
        } else {
            cfg.dflash2_layers = 0;
        }
        if let Some(vocab) = rad.vocab_header() {
            cfg.vocab_size = vocab.n_tokens as usize;
        }
        cfg
    }

    /// Kind of trunk layer `layer` under the Qwen4-35B-A3B schedule.
    pub const fn layer_kind(&self, layer: usize) -> LayerKind {
        let _ = self; // schedule is architecture-pinned, not container-driven
        if layer % 4 == 3 {
            LayerKind::Qsa
        } else {
            LayerKind::Gdn
        }
    }

    /// The full 40-layer kind schedule, indexed by layer.
    pub fn layer_kinds(&self) -> Vec<LayerKind> {
        (0..self.n_layers).map(|l| self.layer_kind(l)).collect()
    }

    /// Count of each kind (Qwen4-35B-A3B: 30 Gdn + 10 Qsa).
    pub fn kind_counts(&self) -> (usize, usize) {
        let kinds = self.layer_kinds();
        let gdn = kinds.iter().filter(|k| **k == LayerKind::Gdn).count();
        let qsa = kinds.len() - gdn;
        (gdn, qsa)
    }
}

/// Outcome of one synthetic single-layer GDN reference step.
#[derive(Clone, Debug)]
pub struct CpuRefLayerOut {
    /// HC-read activation after RMSNorm + FWHT-128 (`hidden_size` floats).
    pub act: Vec<f32>,
    /// GDN layer output `y` (`n_v_heads * 128` floats), fed to the HC write.
    pub y: Vec<f32>,
}

/// Synthetic single-layer CPU reference: HC read -> RMSNorm -> FWHT-128 ->
/// GDN recurrent delta rule -> HC write.
///
/// Mirrors the device chain structurally (not BF16-rounded — this is the
/// f32 oracle):
/// - HC read: `x[e] = sum_b hc_alpha[b] * res[b][e]` over the `hc_count`
///   residual branches (`ferrite_hc_read_rmsnorm_had_i8` twin).
/// - RMSNorm over the whole hidden dim with `eps`.
/// - FWHT-128 per 128-element block (`ferrite_fwht128_wave32` twin, via the
///   bit-exact `fwht_128_inplace` reference).
/// - GDN delta rule per V head: `k_head = v_head % n_k_heads`, stable
///   `log1p(exp(alpha))` softplus decay `exp(ssm_a * softplus)`, sigmoid
///   beta, `S *= decay; S += beta * (v - <S,k>) k; y = <S,q>` — the
///   `ferrite_gdn_recurrent_k128_v128` row-update math.
/// - HC write: `res[b][e] += hc_beta[b] * y` per branch
///   (`ferrite_hc_write_residual` twin).
///
/// `res` is `[hc_count * hidden_size]` and updated in place; `state` is
/// `[n_v_heads * 128 * 128]` (the live GDN plane) and updated in place.
/// Single token only (T=1); batch/step sequencing lives in the engine.
#[allow(clippy::too_many_arguments)]
pub fn cpu_ref_layer_step(
    cfg: &Qwen4ModelConfig,
    res: &mut [f32],
    hc_alpha: &[f32],
    hc_beta: &[f32],
    eps: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha_raw: &[f32],
    beta_raw: &[f32],
    ssm_a: &[f32],
    state: &mut [f32],
) -> CpuRefLayerOut {
    let hidden = cfg.hidden_size;
    let hc = cfg.hc_count;
    assert_eq!(res.len(), hc * hidden, "res must be [hc_count * hidden_size]");
    assert_eq!(hc_alpha.len(), hc);
    assert_eq!(hc_beta.len(), hc);
    assert_eq!(q.len(), cfg.n_k_heads * 128);
    assert_eq!(k.len(), cfg.n_k_heads * 128);
    assert_eq!(v.len(), cfg.n_v_heads * 128);
    assert_eq!(alpha_raw.len(), cfg.n_v_heads);
    assert_eq!(beta_raw.len(), cfg.n_v_heads);
    assert_eq!(ssm_a.len(), cfg.n_v_heads);
    assert_eq!(state.len(), cfg.n_v_heads * 128 * 128);

    // --- HC read: weighted sum of the residual branches. ---
    let mut act = vec![0.0f32; hidden];
    for e in 0..hidden {
        let mut acc = 0.0f32;
        for b in 0..hc {
            acc += hc_alpha[b] * res[b * hidden + e];
        }
        act[e] = acc;
    }

    // --- RMSNorm over the full hidden dim. ---
    let ms = act.iter().map(|x| x * x).sum::<f32>() / hidden as f32;
    let inv_rms = 1.0 / (ms + eps).sqrt();
    for x in act.iter_mut() {
        *x *= inv_rms;
    }

    // --- FWHT-128 per 128-element block (bit-exact reference transform). ---
    for blk in act.chunks_exact_mut(128) {
        let mut arr = [0.0f32; 128];
        arr.copy_from_slice(blk);
        fwht_128_inplace(&mut arr);
        blk.copy_from_slice(&arr);
    }

    // --- GDN recurrent delta rule (one token, per V head). ---
    let mut y = vec![0.0f32; cfg.n_v_heads * 128];
    for v_head in 0..cfg.n_v_heads {
        let k_head = v_head % cfg.n_k_heads;
        let a_coeff = ssm_a[v_head];
        // Stable softplus: log1p(exp(x)), linear tail above 20 (kernel twin).
        let a_in = alpha_raw[v_head];
        let sp = if a_in > 20.0 { a_in } else {(1.0 + a_in.exp()).ln()};
        let decay = (a_coeff * sp).exp();
        let beta = 1.0 / (1.0 + (-beta_raw[v_head]).exp());

        let s_base = v_head * 128 * 128;
        let k_base = k_head * 128;
        let v_base = v_head * 128;
        let q_base = k_head * 128;
        for v_row in 0..128 {
            let s_row = &mut state[s_base + v_row * 128..s_base + v_row * 128 + 128];
            for s in s_row.iter_mut() {
                *s *= decay;
            }
            let sk: f32 = s_row
                .iter()
                .zip(k[k_base..k_base + 128].iter())
                .map(|(s, kk)| s * kk)
                .sum();
            let delta = beta * (v[v_base + v_row] - sk);
            for (s, kk) in s_row.iter_mut().zip(k[k_base..k_base + 128].iter()) {
                *s += delta * kk;
            }
            let yv: f32 = s_row
                .iter()
                .zip(q[q_base..q_base + 128].iter())
                .map(|(s, qq)| s * qq)
                .sum();
            y[v_base + v_row] = yv;
        }
    }

    // --- HC write: res[b][e] += hc_beta[b] * y[e] for every branch. ---
    for b in 0..hc {
        for e in 0..hidden {
            // y is [n_v_heads * 128]; the residual stream is [hidden].
            // Reference contract: y contributes through its first `hidden`
            // elements (n_v_heads * 128 == hidden for Qwen4-35B-A3B).
            res[b * hidden + e] += hc_beta[b] * y[e];
        }
    }

    CpuRefLayerOut { act, y }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Qwen4ModelConfig {
        Qwen4ModelConfig {
            n_layers: 4,
            hidden_size: 256,
            hc_count: 4,
            n_k_heads: 2,
            n_v_heads: 2,
            ..Qwen4ModelConfig::qwen4_35b_a3b()
        }
    }

    #[test]
    fn layer_schedule_is_30_gdn_10_qsa_with_ple_at_layer_1() {
        let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
        let kinds = cfg.layer_kinds();
        assert_eq!(kinds.len(), 40);
        let (gdn, qsa) = cfg.kind_counts();
        assert_eq!((gdn, qsa), (30, 10), "30 Gdn + 10 Qsa trunk layers");
        // Layers 3, 7, 11, ..., 39 are Qsa; every other layer is Gdn.
        for layer in 0..40 {
            let expect_qsa = layer % 4 == 3;
            assert_eq!(
                cfg.layer_kind(layer) == LayerKind::Qsa,
                expect_qsa,
                "layer {layer} kind mismatch"
            );
        }
        assert_eq!(cfg.ple_layer, 1, "PLE injection lives on layer 1");
        // QSA count must agree with the ferrite-kv geometry card.
        assert_eq!(qsa, ferrite_kv::QsaKvGeometry::qwen4_35b_a3b(ferrite_kv::KvDtype::I8).n_qsa_layers);
    }

    #[test]
    fn from_rad_reads_metadata_and_falls_back() {
        use ferrite_weights::{RAD_FORMAT_VER, RAD_MAGIC, RadFileHeader, RadFileKv, rad::RAD_P_INT};

        // Synthetic container: header + string blob + meta table, no dir
        // entries (so has_dflash2 = false) and no vocab header.
        let keys = [
            "n_layers",
            "n_embd",
            "n_head",
            "n_head_kv",
            "head_dim",
            "n_expert",
            "n_expert_used",
            "text_config.hc_count",
        ];
        let vals = [37i64, 1024, 8, 2, 128, 64, 4, 2]; // all differ from defaults
        let mut blob: Vec<u8> = vec![0]; // offset 0 is the empty-string sentinel; keys start at 1
        let mut key_offs = Vec::new();
        for k in keys {
            key_offs.push(blob.len() as u64);
            blob.extend_from_slice(k.as_bytes());
            blob.push(0);
        }
        let header_size = std::mem::size_of::<RadFileHeader>();
        let str_off = header_size as u64;
        let meta_off = str_off + blob.len() as u64;
        let mut file: Vec<u8> = Vec::new();
        let header = {
            let mut h = RadFileHeader {
                magic: RAD_MAGIC,
                version: RAD_FORMAT_VER,
                file_bytes: 0,
                arch_id: 0,
                model_name: 0,
                quant: 0,
                recipe: 0,
                created_by: 0,
                str_off,
                str_bytes: blob.len() as u64,
                meta_off,
                meta_count: keys.len() as u64,
                dir_off: 0,
                dir_count: 0,
                plane_off: 0,
                plane_count: 0,
                enc_off: 0,
                enc_count: 0,
                vocab_off: 0,
                vocab_bytes: 0,
                prof_off: 0,
                prof_count: 0,
                data_off: 0,
                data_bytes: 0,
                aux_vocab_off: 0,
                aux_vocab_bytes: 0,
                reserved: [0; 6],
            };
            h.file_bytes = meta_off + keys.len() as u64 * 24;
            h
        };
        // Safety: repr(C) 248 B header copied out of a live local.
        let header_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                (&header as *const RadFileHeader).cast::<u8>(),
                std::mem::size_of::<RadFileHeader>(),
            )
        };
        file.extend_from_slice(header_bytes);
        file.extend_from_slice(&blob);
        for (i, &off) in key_offs.iter().enumerate() {
            let kv = RadFileKv { key: off, kv_type: RAD_P_INT, pad: 0, raw_val: vals[i] as u64 };
            file.extend_from_slice(unsafe {
                std::slice::from_raw_parts(
                    (&kv as *const RadFileKv).cast::<u8>(),
                    std::mem::size_of::<RadFileKv>(),
                )
            });
        }
        let path = std::env::temp_dir().join("ferrite_model_from_rad_test.rad");
        std::fs::write(&path, &file).unwrap();
        let rad = RadContainer::open(&path).unwrap();

        let cfg = Qwen4ModelConfig::from_rad(&rad);
        // Container values win over the pinned defaults.
        assert_eq!(cfg.n_layers, 37);
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.n_heads, 8);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.hc_count, 2, "text_config.hc_count read when present");
        assert_eq!(cfg.n_experts, 64);
        assert_eq!(cfg.experts_top_k, 4);
        // Absent keys fall back to the pinned Qwen4-35B-A3B values.
        assert_eq!(cfg.n_k_heads, 16, "linear_num_key_heads absent -> fallback");
        assert_eq!(cfg.n_v_heads, 16, "linear_num_value_heads absent -> fallback");
        assert_eq!(cfg.rope_theta, 1.0e7, "rope_theta absent -> pinned default");
        // No dflash entries -> DFlash2 depth 0; no vocab header -> pinned vocab.
        assert_eq!(cfg.dflash2_layers, 0);
        assert_eq!(cfg.vocab_size, 248_077);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_rad_parses_string_typed_numeric_metadata() {
        // Wave 20: the live container stores text_config numbers as
        // strings ("32"). meta_int skips them; from_rad must still pick
        // them up, or n_v_heads silently stays 16 while the recurrent
        // kernel runs 32 V heads (the gdn_state_pong overflow).
        use ferrite_weights::rad::RAD_P_STR;
        let key = "text_config.linear_num_value_heads";
        let mut blob: Vec<u8> = vec![0]; // offset 0 is the empty-string sentinel
        let key_off = blob.len() as u64;
        blob.extend_from_slice(key.as_bytes());
        blob.push(0);
        let val_off = blob.len() as u64;
        blob.extend_from_slice(b"32");
        blob.push(0);
        let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>();
        let str_off = header_size as u64;
        let meta_off = str_off + blob.len() as u64;
        let mut file: Vec<u8> = Vec::new();
        let mut header = ferrite_weights::RadFileHeader {
            magic: ferrite_weights::RAD_MAGIC,
            version: ferrite_weights::RAD_FORMAT_VER,
            file_bytes: 0,
            arch_id: 0,
            model_name: 0,
            quant: 0,
            recipe: 0,
            created_by: 0,
            str_off,
            str_bytes: blob.len() as u64,
            meta_off,
            meta_count: 1,
            dir_off: 0,
            dir_count: 0,
            plane_off: 0,
            plane_count: 0,
            enc_off: 0,
            enc_count: 0,
            vocab_off: 0,
            vocab_bytes: 0,
            prof_off: 0,
            prof_count: 0,
            data_off: 0,
            data_bytes: 0,
            aux_vocab_off: 0,
            aux_vocab_bytes: 0,
            reserved: [0; 6],
        };
        header.file_bytes = meta_off + 24;
        // Safety: repr(C) 248 B header copied out of a live local.
        let header_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                (&header as *const ferrite_weights::RadFileHeader).cast::<u8>(),
                std::mem::size_of::<ferrite_weights::RadFileHeader>(),
            )
        };
        file.extend_from_slice(header_bytes);
        file.extend_from_slice(&blob);
        let kv = ferrite_weights::RadFileKv {
            key: key_off,
            kv_type: RAD_P_STR,
            pad: 0,
            raw_val: val_off,
        };
        file.extend_from_slice(unsafe {
            std::slice::from_raw_parts(
                (&kv as *const ferrite_weights::RadFileKv).cast::<u8>(),
                std::mem::size_of::<ferrite_weights::RadFileKv>(),
            )
        });
        let path = std::env::temp_dir().join("ferrite_model_from_rad_str_meta_test.rad");
        std::fs::write(&path, &file).unwrap();
        let rad = RadContainer::open(&path).unwrap();
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        assert_eq!(cfg.n_v_heads, 32, "string '32' must win over the pinned 16");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn from_rad_reads_rope_theta_float_and_string_fallbacks() {
        // Wave 24B: the live container carries `rope_theta` as a
        // RAD_KV_F64 Float AND the string
        // `text_config.rope_parameters.rope_theta`. The Float key wins;
        // the string is the fallback; an absent key keeps 1.0e7.
        use ferrite_weights::rad::{RAD_KV_F64, RAD_P_STR};

        // Build a synthetic container with two meta entries:
        //   rope_theta (Float) = 2.0e7
        //   text_config.rope_parameters.rope_theta (Str) = "3000000"
        let mut blob: Vec<u8> = vec![0]; // offset 0 = empty-string sentinel
        let key1_off = blob.len() as u64;
        blob.extend_from_slice(b"rope_theta\0");
        let key2_off = blob.len() as u64;
        blob.extend_from_slice(b"text_config.rope_parameters.rope_theta\0");
        let val_off = blob.len() as u64;
        blob.extend_from_slice(b"3000000\0");

        let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>();
        let str_off = header_size as u64;
        let meta_off = str_off + blob.len() as u64;
        let mut header = ferrite_weights::RadFileHeader {
            magic: ferrite_weights::RAD_MAGIC,
            version: ferrite_weights::RAD_FORMAT_VER,
            file_bytes: 0,
            arch_id: 0,
            model_name: 0,
            quant: 0,
            recipe: 0,
            created_by: 0,
            str_off,
            str_bytes: blob.len() as u64,
            meta_off,
            meta_count: 2,
            dir_off: 0,
            dir_count: 0,
            plane_off: 0,
            plane_count: 0,
            enc_off: 0,
            enc_count: 0,
            vocab_off: 0,
            vocab_bytes: 0,
            prof_off: 0,
            prof_count: 0,
            data_off: 0,
            data_bytes: 0,
            aux_vocab_off: 0,
            aux_vocab_bytes: 0,
            reserved: [0; 6],
        };
        header.file_bytes = meta_off + 2 * 24;

        fn bytes_of<T>(v: &T) -> &[u8] {
            unsafe {
                std::slice::from_raw_parts(
                    (v as *const T).cast::<u8>(),
                    std::mem::size_of_val(v),
                )
            }
        }
        let mut file: Vec<u8> = Vec::new();
        file.extend_from_slice(bytes_of(&header));
        file.extend_from_slice(&blob);
        // Entry 1: rope_theta as RAD_KV_F64 (raw_val = f64 bits).
        let kv1 = ferrite_weights::RadFileKv {
            key: key1_off,
            kv_type: RAD_KV_F64,
            pad: 0,
            raw_val: 2.0e7f64.to_bits(),
        };
        file.extend_from_slice(bytes_of(&kv1));
        // Entry 2: the string fallback.
        let kv2 = ferrite_weights::RadFileKv {
            key: key2_off,
            kv_type: RAD_P_STR,
            pad: 0,
            raw_val: val_off,
        };
        file.extend_from_slice(bytes_of(&kv2));

        let path = std::env::temp_dir().join("ferrite_model_rope_theta_test.rad");
        std::fs::write(&path, &file).unwrap();
        let rad = RadContainer::open(&path).unwrap();
        let cfg = Qwen4ModelConfig::from_rad(&rad);
        // The Float key wins over the string fallback.
        assert_eq!(cfg.rope_theta, 2.0e7, "RAD_KV_F64 rope_theta must win");

        // Absent both keys -> pinned default.
        let rad_empty = {
            let header_size = std::mem::size_of::<ferrite_weights::RadFileHeader>();
            let mut h = ferrite_weights::RadFileHeader {
                magic: ferrite_weights::RAD_MAGIC,
                version: ferrite_weights::RAD_FORMAT_VER,
                file_bytes: header_size as u64,
                meta_off: header_size as u64,
                meta_count: 0,
                str_off: 0,
                str_bytes: 0,
                ..header
            };
            h.dir_off = 0;
            h.file_bytes = header_size as u64;
            let mut f: Vec<u8> = Vec::new();
            f.extend_from_slice(bytes_of(&h));
            let p2 = std::env::temp_dir().join("ferrite_model_rope_theta_empty.rad");
            std::fs::write(&p2, &f).unwrap();
            let r = RadContainer::open(&p2).unwrap();
            std::fs::remove_file(&p2).ok();
            r
        };
        let cfg_empty = Qwen4ModelConfig::from_rad(&rad_empty);
        assert_eq!(cfg_empty.rope_theta, 1.0e7, "absent rope_theta -> pinned default");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn cpu_ref_layer_step_is_deterministic_and_updates_state() {
        let cfg = tiny_cfg();
        let hidden = cfg.hidden_size;
        let mut res = vec![0.1f32; cfg.hc_count * hidden];
        let mut state = vec![0.05f32; cfg.n_v_heads * 128 * 128];
        let hc_alpha = [0.25f32; 4];
        let hc_beta = [0.5f32; 4];
        let q: Vec<f32> = (0..cfg.n_k_heads * 128).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let k: Vec<f32> = (0..cfg.n_k_heads * 128).map(|i| (i as f32) * 0.02 - 0.3).collect();
        let v: Vec<f32> = (0..cfg.n_v_heads * 128).map(|i| (i as f32) * 0.015 + 0.1).collect();
        let alpha_raw = [-1.0f32, 0.5];
        let beta_raw = [0.0f32, 1.0]; // sigmoid(0) = 0.5, sigmoid(1) ~ 0.731
        let ssm_a = [-0.1f32, -0.2];

        let out1 = cpu_ref_layer_step(&cfg, &mut res, &hc_alpha, &hc_beta, 1e-5, &q, &k, &v, &alpha_raw, &beta_raw, &ssm_a, &mut state);
        let state_after_1 = state.clone();
        let res_after_1 = res.clone();
        // Second step on the updated state must differ (recurrent memory).
        let out2 = cpu_ref_layer_step(&cfg, &mut res, &hc_alpha, &hc_beta, 1e-5, &q, &k, &v, &alpha_raw, &beta_raw, &ssm_a, &mut state);

        // Determinism: same inputs from the same state give the same output.
        let mut state_replay = state_after_1.clone();
        let out_replay = cpu_ref_layer_step(&cfg, &mut res_after_1.clone(), &hc_alpha, &hc_beta, 1e-5, &q, &k, &v, &alpha_raw, &beta_raw, &ssm_a, &mut state_replay);
        assert_eq!(out_replay.y, out2.y, "same (state, inputs) must replay identically");
        assert_eq!(out_replay.act, out2.act);

        // The two steps differ: the recurrent state moved.
        assert_ne!(out1.y, out2.y);
        assert_ne!(state_after_1, state, "GDN state plane must update");
        // HC write touched every branch.
        assert!(res.iter().enumerate().any(|(i, &r)| r != res_after_1[i]));

        // Activation sanity: RMSNorm + FWHT keep magnitudes bounded.
        assert!(out2.act.iter().all(|x| x.abs() < 1e3));
        assert!(out2.y.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn cpu_ref_gdn_head_pairing_uses_modulo() {
        // n_v_heads > n_k_heads: v_head 2 must pair with k_head 0.
        let cfg = Qwen4ModelConfig {
            hidden_size: 256,
            hc_count: 4,
            n_k_heads: 1,
            n_v_heads: 3,
            ..Qwen4ModelConfig::qwen4_35b_a3b()
        };
        let hidden = cfg.hidden_size;
        let mut res = vec![0.0f32; cfg.hc_count * hidden];
        let mut state = vec![0.0f32; cfg.n_v_heads * 128 * 128];
        let q = vec![1.0f32; cfg.n_k_heads * 128];
        let k = vec![1.0f32; cfg.n_k_heads * 128];
        let v = vec![1.0f32; cfg.n_v_heads * 128];
        let alpha_raw = [0.0f32; 3];
        let beta_raw = [0.0f32; 3];
        let ssm_a = [0.0f32; 3]; // decay = exp(0 * softplus(0)) = 1
        // All three V heads see the same single K head -> identical y rows.
        let out = cpu_ref_layer_step(&cfg, &mut res, &[0.25; 4], &[0.25; 4], 1e-5, &q, &k, &v, &alpha_raw, &beta_raw, &ssm_a, &mut state);
        let per_head: Vec<&[f32]> = out.y.chunks(128).collect();
        assert_eq!(per_head[0], per_head[1]);
        assert_eq!(per_head[1], per_head[2], "v_head % n_k_heads pairs all V heads onto K head 0");
    }
}