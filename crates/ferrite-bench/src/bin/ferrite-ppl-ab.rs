//! Ferrite-native exact Perplexity (PPL), Prefill-vs-Decode Logit-Parity,
//! and Full-Vocab KL-Divergence evaluator (`ferrite-ppl-ab`) for R9700 (`gfx1201`).
//!
//! Runs a deterministic multi-domain corpus (~1,100 tokens covering Rust/Python
//! code, Hermes XML tool calls, arithmetic/logic reasoning, and systems prose)
//! through `Gfx1201LiveBackend`, computes exact 248,077-class `f32` logits via
//! `ferrite_dense_i8_proj_f32_batched` against `output.weight`, and reports:
//! - Overall & per-domain Perplexity (PPL), mean NLL, and Top-1 token accuracy.
//! - Optional `T=1` decode vs `T=chunk` prefill logit parity (`KL`, `max_abs`,
//!   and argmax match %) to catch any prefill-vs-decode kernel divergence.
//! - Optional `--save-logits <bin>` / `--ref-logits <bin>` to measure exact
//!   full-vocab `KL(ref || cand)` and top-1 argmax agreement between two `.rad`
//!   containers (e.g., `i8trunk-s10.rad` vs a promoted mixed-precision candidate).
//!
//! Usage:
//!   FERRITE_REQUIRE_GPU=1 flock /tmp/ferrite-gfx1201.lock \
//!       ferrite-ppl-ab --model <model.rad> [--chunk 256] [--check-t1 64] \
//!       [--save-logits /tmp/ref.bin | --ref-logits /tmp/ref.bin]

use std::env;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrite_hal::R9700_PROFILE;
use ferrite_hal::arena::{StepControlSlot, VramArenaPlanner};
use ferrite_hal::hip_ffi::{HipRuntime, VramBuffer, launch_kernel, select_gfx1201_device};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_runtime::layer_bindings::{
    ActivationScratchLayout, ExactScratchLayout, compute_device_layout, qsa_pages_from_env,
};
use ferrite_runtime::ple_exact::{PleNgramGatherer, PleState};
use ferrite_runtime::{Gfx1201LiveBackend, LoadedKernelTable, PleSeam, Qwen4ModelConfig};
use ferrite_weights::{RadContainer, RadTokenEmbeddingLookup, RadTokenizer, WeightUploadPlan};

const LOCK_PATH: &str = "/tmp/ferrite-gfx1201.lock";
const GIB: u64 = 1 << 30;

const CORPUS_SECTIONS: &[(&str, &str)] = &[
    (
        "code",
        r#"<|im_start|>user
Implement a bounded lock-free ring buffer and an incremental JSONL aggregator in Rust and Python.
<|im_end|>
<|im_start|>assistant
```rust
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct RingBuffer<T> {
    buf: Vec<Option<T>>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl<T> RingBuffer<T> {
    pub fn with_power_of_two(cap: usize) -> Self {
        assert!(cap.is_power_of_two() && cap >= 2);
        let mut buf = Vec::with_capacity(cap);
        buf.resize_with(cap, || None);
        Self { buf, mask: cap - 1, head: AtomicUsize::new(0), tail: AtomicUsize::new(0) }
    }

    pub fn len(&self) -> usize {
        self.tail.load(Ordering::Acquire).wrapping_sub(self.head.load(Ordering::Acquire))
    }
}
```
```python
import json
from collections import defaultdict

def aggregate_jsonl(lines):
    valid = 0
    invalid = 0
    totals = defaultdict(float)
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("key"), str):
            invalid += 1
            continue
        val = obj.get("value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            invalid += 1
            continue
        totals[obj["key"]] += float(val)
        valid += 1
    return {"valid": valid, "invalid": invalid, "totals": dict(totals)}
```<|im_end|>
"#,
    ),
    (
        "tool",
        r#"<|im_start|>system
You have access to tools: terminal(command), read_file(path), patch(path, old, new).
When editing a file, emit a valid <tool_call> XML block with exact JSON parameters.
<|im_end|>
<|im_start|>user
Check the current git commit and update timeout_ms from 5000 to 12000 in /srv/app/config.toml.
<|im_end|>
<|im_start|>assistant
<think>
First inspect the git HEAD with terminal, then read /srv/app/config.toml or apply the exact patch to change timeout_ms from 5000 to 12000.
</think>
<tool_call>
<function=terminal>
<parameter=command>git rev-parse --short HEAD</parameter>
</function>
</tool_call>
<tool_call>
<function=patch>
<parameter=path>/srv/app/config.toml</parameter>
<parameter=old>timeout_ms = 5000</parameter>
<parameter=new>timeout_ms = 12000</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
a679be5
</tool_response>
<tool_response>
Patched /srv/app/config.toml successfully.
</tool_response>
<|im_end|>
<|im_start|>assistant
<think>
Both tool calls succeeded cleanly. Summarize the commit and updated timeout concisely.
</think>
Updated `timeout_ms` from `5000` to `12000` in `/srv/app/config.toml` on commit `a679be5`.<|im_end|>
"#,
    ),
    (
        "reason",
        r#"<|im_start|>user
Solve step by step:
1. Compute 17^13 mod 100.
2. Five jobs P, Q, R, S, T run in slots 1..5. P runs immediately before T. R runs after S. Q runs in slot 5. T is not in slot 3. Find the unique schedule.
<|im_end|>
<|im_start|>assistant
<think>
Part 1: By Euler's theorem, phi(100) = 40 and gcd(17, 100) = 1.
17^2 = 289 == 89 (mod 100).
17^4 == 89^2 = 7921 == 21 (mod 100).
17^8 == 21^2 = 441 == 41 (mod 100).
17^13 = 17^8 * 17^4 * 17 == 41 * 21 * 17 = 861 * 17 == 61 * 17 = 1037 == 37 (mod 100).

Part 2: Q = 5. Remaining slots for {P, T, R, S} are {1, 2, 3, 4}.
Since P is immediately before T, (P, T) can be (1, 2), (2, 3), or (3, 4).
T != 3 eliminates (2, 3).
If (P, T) = (3, 4), then {S, R} take {1, 2} with S < R => S=1, R=2 -> S-R-P-T-Q.
Wait: check if another constraint forbids S=1; if both (1,2) and (3,4) work, list S-R-P-T-Q and P-T-S-R-Q clearly.
</think>
1. `17^13 mod 100 = 37`.
2. With `Q = 5` and `T != 3`, valid schedules placing `P` immediately before `T` and `S` before `R` are `P-T-S-R-Q` and `S-R-P-T-Q`.<|im_end|>
"#,
    ),
    (
        "prose",
        r#"<|im_start|>user
Explain why discrete RDNA 4 GPUs favor power-of-two aligned quantization tiles and how FWHT-128 rotation removes activation outliers before INT8 quantization.
<|im_end|>
<|im_start|>assistant
Discrete RDNA 4 compute units execute Wave32 instructions backed by 128-byte cache lines and 32-bank local data share memory. When weight blocks align to 128-byte or 256-byte boundaries, every lane within a wave fetches contiguous elements in a single coalesced memory transaction without bank conflicts or misaligned tail reads. Applying a 128-point Fast Walsh-Hadamard Transform across each channel group spreads isolated heavy-tail activation spikes uniformly across all 128 coordinates. Because the Hadamard matrix is orthogonal and self-inverse up to the 1/128 scaling factor, rotating both activations and weights preserves inner products exactly while shrinking the dynamic range so symmetric 8-bit integer codes achieve less than one percent relative L2 reconstruction error.<|im_end|>
"#,
    ),
];

enum GpuLock {
    Owned(#[allow(dead_code)] File),
    External,
}

fn acquire_gpu_lock() -> Result<GpuLock, String> {
    let lock_target = Path::new(LOCK_PATH);
    if let Ok(entries) = std::fs::read_dir("/proc/self/fd") {
        for entry in entries.flatten() {
            let Ok(fd_num) = entry.file_name().to_string_lossy().parse::<i32>() else {
                continue;
            };
            if fd_num < 3 {
                continue;
            }
            if let Ok(link) = std::fs::read_link(entry.path())
                && link == lock_target
            {
                let rc = unsafe { libc::flock(fd_num, libc::LOCK_EX | libc::LOCK_NB) };
                if rc == 0 {
                    return Ok(GpuLock::External);
                }
            }
        }
    }
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(LOCK_PATH)
        .map_err(|e| format!("open {LOCK_PATH}: {e}"))?;
    for attempt in 0..6 {
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(GpuLock::Owned(file));
        }
        if attempt < 5 {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    Err(format!("flock {LOCK_PATH} held by another process"))
}

struct TokenMetrics {
    nll: f64,
    argmax: u32,
    top1_hit: bool,
    log_probs: Option<Vec<f32>>,
}

fn eval_logits_chunk(
    logits: &[f32],
    next_tokens: &[u32],
    vocab_size: usize,
    keep_log_probs: bool,
) -> Vec<TokenMetrics> {
    let n_tok = next_tokens.len();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(n_tok.max(1));
    let mut results: Vec<Option<TokenMetrics>> = (0..n_tok).map(|_| None).collect();
    let chunk_size = n_tok.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut res_rest = results.as_mut_slice();
        let mut base_idx = 0usize;
        while !res_rest.is_empty() {
            let take = chunk_size.min(res_rest.len());
            let (slot_chunk, next_rest) = res_rest.split_at_mut(take);
            let start = base_idx;
            res_rest = next_rest;
            base_idx += take;
            s.spawn(move || {
                for local in 0..take {
                    let i = start + local;
                    let row = &logits[i * vocab_size..(i + 1) * vocab_size];
                    let target = next_tokens[i] as usize;
                    let mut max_v = f32::NEG_INFINITY;
                    let mut best_id = 0u32;
                    for (v_idx, &val) in row.iter().enumerate() {
                        if val > max_v {
                            max_v = val;
                            best_id = v_idx as u32;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for &val in row {
                        sum_exp += ((val - max_v) as f64).exp();
                    }
                    let lse = (max_v as f64) + sum_exp.ln();
                    let nll = lse - (row[target] as f64);
                    let lp = if keep_log_probs {
                        let lse_f = lse as f32;
                        Some(row.iter().map(|&val| val - lse_f).collect())
                    } else {
                        None
                    };
                    slot_chunk[local] = Some(TokenMetrics {
                        nll,
                        argmax: best_id,
                        top1_hit: best_id == next_tokens[i],
                        log_probs: lp,
                    });
                }
            });
        }
    });
    results.into_iter().map(|o| o.unwrap()).collect()
}

fn run_chunk_logits(
    backend: &mut Gfx1201LiveBackend,
    rt: &Arc<HipRuntime>,
    d_logits: &VramBuffer,
    embed: &RadTokenEmbeddingLookup,
    rad: &RadContainer,
    gatherer: &PleNgramGatherer,
    ple_state: &mut PleState,
    tokens: &[u32],
    start_pos: usize,
    hidden: usize,
    vocab_size: usize,
) -> Result<Vec<f32>, String> {
    let t = tokens.len();
    let mut emb_rows: Vec<Vec<u16>> = Vec::with_capacity(t);
    let mut tids: Vec<i64> = Vec::with_capacity(t);
    for &tok in tokens {
        let mut row = vec![0u16; hidden];
        embed
            .embed_token_bf16(rad, tok, &mut row)
            .map_err(|e| format!("embed: {e}"))?;
        emb_rows.push(row);
        tids.push(tok as i64);
    }
    let emb_refs: Vec<&[u16]> = emb_rows.iter().map(|r| r.as_slice()).collect();
    let ctrl = StepControlSlot {
        step_index: start_pos as u32,
        batch_tokens: t as u32,
        ..StepControlSlot::default()
    };
    let ple = PleSeam::Gpu(gatherer, ple_state);
    backend
        .execute_exact_trunk_step_with_embeddings(ctrl, &emb_refs, &tids, start_pos, Some(ple))
        .map_err(|e| format!("trunk step pos={start_pos} T={t}: {e}"))?;

    // Compute exact full-vocab f32 logits from the final post-HC `norm_i8` / `norm_scales`.
    let (norm_i8_ptr, norm_sc_ptr, lm_head_ptr, lm_sc_ptr, sh) = {
        let scratch = backend
            .exact_scratch()
            .as_ref()
            .ok_or("missing exact scratch")?;
        let arena = backend.arena();
        let bindings = backend.bindings().as_ref().ok_or("missing bindings")?;
        (
            arena.slice_device_ptr(&scratch.norm_i8),
            arena.slice_device_ptr(&scratch.norm_scales),
            bindings.lm_head,
            bindings.scale_addr_or_fallback(bindings.lm_head, bindings.lm_head),
            backend.stream_handle(),
        )
    };
    let k_proj = backend
        .kernels()
        .kernel("ferrite_dense_i8_proj_f32_batched")
        .map_err(|e| format!("load dense_i8_proj_f32_batched: {e}"))?;
    let mut ka = KernelArgs::new();
    ka.push(norm_i8_ptr)
        .push(norm_sc_ptr)
        .push(lm_head_ptr)
        .push(lm_sc_ptr)
        .push(d_logits.ptr() as u64)
        .push(hidden as u32)
        .push(vocab_size as u32)
        .push(t as u32);
    launch_kernel(
        k_proj,
        [vocab_size.div_ceil(128) as u32, t.div_ceil(16) as u32, 1],
        [256, 1, 1],
        0,
        sh,
        &mut ka,
    )
    .map_err(|e| format!("launch lm_head full logits: {e}"))?;

    let mut host = vec![0.0f32; t * vocab_size];
    rt.memcpy_dtoh_async(
        host.as_mut_ptr() as *mut c_void,
        d_logits.ptr() as *const c_void,
        host.len() * 4,
        sh,
    )
    .map_err(|e| format!("dtoh logits: {e}"))?;
    rt.stream_synchronize(sh)
        .map_err(|e| format!("sync logits: {e}"))?;
    Ok(host)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if env::var("FERRITE_REQUIRE_GPU").unwrap_or_default() != "1" {
        println!("SKIP: set FERRITE_REQUIRE_GPU=1 (and hold /tmp/ferrite-gfx1201.lock)");
        return ExitCode::SUCCESS;
    }
    let mut model_path: Option<PathBuf> = None;
    let mut chunk_t: usize = 256;
    let mut check_t1: usize = 64;
    let mut save_logits: Option<PathBuf> = None;
    let mut ref_logits: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                model_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--chunk" => {
                chunk_t = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(256);
                i += 2;
            }
            "--check-t1" => {
                check_t1 = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(64);
                i += 2;
            }
            "--save-logits" => {
                save_logits = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--ref-logits" => {
                ref_logits = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(model_path) = model_path else {
        eprintln!("ERROR: --model <path.rad> required");
        return ExitCode::FAILURE;
    };

    let _lock = match acquire_gpu_lock() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Keep QSA KV compact (8192 tokens) so 21+ GiB model + full logits buffer easily fits R9700 32 GiB.
    if env::var("FERRITE_MAX_CONTEXT").is_err() {
        unsafe { env::set_var("FERRITE_MAX_CONTEXT", "8192") };
    }

    let t0 = Instant::now();
    let rt = Arc::new(HipRuntime::load().expect("HipRuntime::load"));
    select_gfx1201_device(&rt).expect("select_gfx1201_device");
    let rad = RadContainer::open(&model_path).expect("open .rad");
    let cfg = Qwen4ModelConfig::from_rad(&rad);
    let tok = RadTokenizer::from_container(&rad).expect("RadTokenizer::from_container");

    // Tokenize the 4-domain corpus and record domain spans.
    let mut all_tokens: Vec<u32> = Vec::new();
    let mut domain_spans: Vec<(&'static str, usize, usize)> = Vec::new();
    for &(dom, text) in CORPUS_SECTIONS {
        let start = all_tokens.len();
        let ids = tok.encode(text);
        all_tokens.extend(ids);
        let end = all_tokens.len();
        domain_spans.push((dom, start, end));
    }
    let n_eval = all_tokens.len().saturating_sub(1);
    let max_t = chunk_t.max(64);

    let plan = WeightUploadPlan::build(&rad, R9700_PROFILE.vram_bytes).expect("upload plan");
    let (_, dev_weights) = compute_device_layout(&rad, &plan).expect("device layout");
    let mut planner = VramArenaPlanner::new(usize::MAX);
    let act_b = ActivationScratchLayout::carve(&mut planner, &cfg, max_t)
        .expect("act scratch")
        .total_bytes();
    let exact_b = ExactScratchLayout::carve_exact_batched(&mut planner, &cfg, max_t, 1, qsa_pages_from_env())
        .expect("exact scratch")
        .total_bytes();
    let cap = (dev_weights as usize)
        .saturating_add(act_b)
        .saturating_add(exact_b)
        .saturating_add(64 * 1024 * 1024);

    let kernels = LoadedKernelTable::load(&rt).expect("LoadedKernelTable::load");
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
        Arc::clone(&rt),
        kernels,
        cap,
        &cfg,
        max_t,
        1,
        &plan,
        Some(&rad),
    )
    .expect("Gfx1201LiveBackend::new_with_bindings_exact");
    backend.upload_weights(&rad, &plan).expect("upload_weights");
    // Disable HIP graph capture so arbitrary chunk tail lengths run cleanly.
    backend.set_exact_hip_graph(false);

    let (gu_mask, dn_mask) = backend
        .bindings()
        .as_ref()
        .map(|b| (b.moe_gate_up_i8_mask, b.moe_down_i8_mask))
        .unwrap_or((0, 0));

    backend.open_setup_window();
    let d_logits = VramBuffer::alloc(&rt, max_t * cfg.vocab_size * 4).expect("alloc d_logits");
    backend.freeze_allocs();

    let embed = RadTokenEmbeddingLookup::new(&rad);
    let gatherer = PleNgramGatherer::new(&rad);
    let mut ple_state = PleState::cold();

    let need_lp = save_logits.is_some() || ref_logits.is_some() || check_t1 > 0;
    let mut all_nll: Vec<f64> = Vec::with_capacity(n_eval);
    let mut all_argmax: Vec<u32> = Vec::with_capacity(n_eval);
    let mut all_top1: Vec<bool> = Vec::with_capacity(n_eval);
    let mut tchunk_head_lp: Vec<Vec<f32>> = Vec::new();

    let mut save_writer = save_logits.as_ref().map(|p| {
        let f = File::create(p).expect("create save_logits");
        BufWriter::with_capacity(8 * 1024 * 1024, f)
    });
    let mut ref_reader = ref_logits.as_ref().map(|p| {
        let f = File::open(p).expect("open ref_logits");
        BufReader::with_capacity(8 * 1024 * 1024, f)
    });

    let mut kl_sum = 0.0f64;
    let mut kl_count = 0usize;
    let mut top1_agree = 0usize;

    let mut pos = 0usize;
    while pos < n_eval {
        let take = chunk_t.min(n_eval - pos);
        let logits = run_chunk_logits(
            &mut backend,
            &rt,
            &d_logits,
            &embed,
            &rad,
            &gatherer,
            &mut ple_state,
            &all_tokens[pos..pos + take],
            pos,
            cfg.hidden_size,
            cfg.vocab_size,
        )
        .expect("run_chunk_logits");
        let next_toks = &all_tokens[pos + 1..pos + 1 + take];
        let keep_lp_here =
            need_lp && (save_writer.is_some() || ref_reader.is_some() || pos < check_t1);
        let metrics = eval_logits_chunk(&logits, next_toks, cfg.vocab_size, keep_lp_here);

        for (local_i, m) in metrics.into_iter().enumerate() {
            let global_i = pos + local_i;
            all_nll.push(m.nll);
            all_argmax.push(m.argmax);
            all_top1.push(m.top1_hit);
            if let Some(lp) = m.log_probs {
                if let Some(w) = save_writer.as_mut() {
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(lp.as_ptr().cast::<u8>(), lp.len() * 4)
                    };
                    w.write_all(bytes).expect("write log_probs");
                }
                if let Some(r) = ref_reader.as_mut() {
                    let mut ref_lp = vec![0.0f32; cfg.vocab_size];
                    let bytes: &mut [u8] = unsafe {
                        std::slice::from_raw_parts_mut(
                            ref_lp.as_mut_ptr().cast::<u8>(),
                            ref_lp.len() * 4,
                        )
                    };
                    r.read_exact(bytes).expect("read ref log_probs");
                    let mut ref_best = 0u32;
                    let mut ref_max = f32::NEG_INFINITY;
                    let mut kl = 0.0f64;
                    for v in 0..cfg.vocab_size {
                        let rlp = ref_lp[v];
                        if rlp > ref_max {
                            ref_max = rlp;
                            ref_best = v as u32;
                        }
                        let p = (rlp as f64).exp();
                        if p > 1e-12 {
                            kl += p * ((rlp as f64) - (lp[v] as f64));
                        }
                    }
                    kl_sum += kl.max(0.0);
                    kl_count += 1;
                    if ref_best == m.argmax {
                        top1_agree += 1;
                    }
                }
                if global_i < check_t1 {
                    tchunk_head_lp.push(lp);
                }
            }
        }
        pos += take;
    }
    if let Some(mut w) = save_writer {
        w.flush().expect("flush save_logits");
    }

    let mean_nll = all_nll.iter().sum::<f64>() / all_nll.len() as f64;
    let ppl = mean_nll.exp();
    let acc = 100.0 * all_top1.iter().filter(|&&b| b).count() as f64 / all_top1.len() as f64;

    println!("=== Ferrite Exact Perplexity & Logit-KL Probe ===");
    println!("Model:        {}", model_path.display());
    println!(
        "Masks:        gate_up={gu_mask:#012x} down={dn_mask:#012x} | chunk_T={chunk_t} | tokens={n_eval} | elapsed={:.1}s",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "OVERALL:      PPL = {ppl:.4}  |  NLL = {mean_nll:.5} nats/tok  |  Top-1 Acc = {acc:.2}%"
    );
    for &(dom, s, e) in &domain_spans {
        let end = e.min(n_eval);
        if end <= s {
            continue;
        }
        let sub_nll = all_nll[s..end].iter().sum::<f64>() / (end - s) as f64;
        let sub_acc =
            100.0 * all_top1[s..end].iter().filter(|&&b| b).count() as f64 / (end - s) as f64;
        println!(
            "  [{dom:<6}]    PPL = {:7.4}  |  NLL = {sub_nll:.5}  |  Top-1 = {sub_acc:5.2}%  ({} toks)",
            sub_nll.exp(),
            end - s
        );
    }
    if kl_count > 0 {
        println!(
            "VS REF LOGITS: KL(ref || cand) = {:.6} nats/tok  |  Top-1 Agree = {:.2}% ({top1_agree}/{kl_count})",
            kl_sum / kl_count as f64,
            100.0 * top1_agree as f64 / kl_count as f64
        );
    }

    // Optional T=1 decode vs T=chunk prefill logit parity check!
    if check_t1 > 0 && !tchunk_head_lp.is_empty() {
        backend.reset_all_decode_state(1).expect("reset state");
        ple_state = PleState::cold();
        let n_chk = check_t1.min(tchunk_head_lp.len());
        let mut t1_kl_sum = 0.0f64;
        let mut t1_agree = 0usize;
        let mut t1_max_abs = 0.0f32;
        for step_pos in 0..n_chk {
            let logits = run_chunk_logits(
                &mut backend,
                &rt,
                &d_logits,
                &embed,
                &rad,
                &gatherer,
                &mut ple_state,
                &all_tokens[step_pos..step_pos + 1],
                step_pos,
                cfg.hidden_size,
                cfg.vocab_size,
            )
            .expect("t1 step");
            let m = eval_logits_chunk(&logits, &[all_tokens[step_pos + 1]], cfg.vocab_size, true)
                .pop()
                .unwrap();
            let lp_t1 = m.log_probs.unwrap();
            let lp_tc = &tchunk_head_lp[step_pos];
            if m.argmax == all_argmax[step_pos] {
                t1_agree += 1;
            }
            let mut kl = 0.0f64;
            for v in 0..cfg.vocab_size {
                let d = (lp_t1[v] - lp_tc[v]).abs();
                if d > t1_max_abs {
                    t1_max_abs = d;
                }
                let p = (lp_t1[v] as f64).exp();
                if p > 1e-12 {
                    kl += p * ((lp_t1[v] as f64) - (lp_tc[v] as f64));
                }
            }
            t1_kl_sum += kl.max(0.0);
        }
        let mean_t1_kl = t1_kl_sum / n_chk as f64;
        println!(
            "PREFILL vs DECODE (T={chunk_t} vs T=1 over {n_chk} toks): KL = {mean_t1_kl:.6} | Top-1 Agree = {:.2}% ({t1_agree}/{n_chk}) | max_lp_diff = {t1_max_abs:.4}",
            100.0 * t1_agree as f64 / n_chk as f64
        );
        if mean_t1_kl > 0.05 {
            eprintln!("FAIL: Prefill vs Decode KL too high ({mean_t1_kl:.6})!");
            return ExitCode::FAILURE;
        }
    }

    let _ = GIB;
    ExitCode::SUCCESS
}
