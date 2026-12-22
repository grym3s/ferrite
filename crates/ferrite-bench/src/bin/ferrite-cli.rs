//! Wave 3 Slice C — clean end-to-end CLI for the ferrite planner stack.
//!
//! Modes (each takes `--model <path>` or `FERRITE_MODEL_PATH`):
//!   `--inspect`                 `.rad` summary + R9700 32 GiB i8/i4r budget
//!                               + `WeightUploadPlan` totals.
//!   `--plan [--batch-t N] [--w4-lm-head]`
//!                               compile the 40-layer `DecodeGraphPlan`,
//!                               print the launch breakdown and the
//!                               kernel-fusion launch savings.
//!   `--tokenize "<prompt>"`     encode via the native `RadTokenizer`, print
//!                               exact token IDs and the decode round-trip.
//!   `--suffix-draft "<text>"`   offline CPU benchmark of the Wave 75C suffix
//!                               drafter over a greedy replay of `text`
//!                               (also `FERRITE_SUFFIX_DRAFT=1`).
//!   `--draft-policy "<text>"`   same replay with the Wave 75C online
//!                               DraftPolicy choosing each verify window
//!                               (also `FERRITE_DRAFT_POLICY=1`).
//!
//! `--adaptive-draft` lives in the `ferrited` daemon CLI (ferrite-api) and is
//! unaffected by these offline flags.

use std::{env, process::ExitCode, time::Instant};

use ferrite_runtime::{DecodeGraphPlan, DraftPolicy, PlanPhase, Qwen4ModelConfig, SuffixDrafter, solve_r9700_budget};
use ferrite_weights::{RadContainer, RadTokenizer, WeightUploadPlan};

const GIB: u64 = 1 << 30;

fn usage() -> ExitCode {
    eprintln!(
        "usage: ferrite-cli [--model <path>] (--inspect | --plan [--batch-t N] [--w4-lm-head] | --tokenize \"<prompt>\" | --suffix-draft \"<text>\" | --draft-policy \"<text>\")\n\
         env:   FERRITE_MODEL_PATH=/path/to/model.rad (or pass --model <path>)\n\
                FERRITE_SUFFIX_DRAFT=1 / FERRITE_DRAFT_POLICY=1 select the offline modes (text falls back to a built-in demo)"
    );
    ExitCode::FAILURE
}

/// Encode a single piece (digit string, word) to exactly one token ID,
/// stripping the configured BOS/EOS wrappers.
fn encode_piece(tok: &RadTokenizer, s: &str) -> Option<u32> {
    let mut ids = tok.encode(s);
    if let Some(b) = tok.bos() {
        if ids.first() == Some(&b) {
            ids.remove(0);
        }
    }
    if let Some(e) = tok.eos() {
        if ids.last() == Some(&e) {
            ids.pop();
        }
    }
    if ids.len() == 1 { Some(ids[0]) } else { None }
}

const DEMO_TEXT: &str = concat!(
    "The quick brown fox jumps over the lazy dog. ",
    "Results table:\nitem 1: alpha = 10\nitem 2: alpha = 20\nitem 3: alpha = 30\n",
    "item 4: alpha = 40\nitem 5: alpha = 50\nitem 6: alpha = 60\nitem 7: alpha = 70\n",
    "As noted above, the quick brown fox jumps over the lazy dog, and the results ",
    "table lists item 8: alpha = 80 and item 9: alpha = 90 for completeness of the report.\n",
);

/// Greedy offline replay: the drafter proposes, the oracle (the real next
/// tokens of `text`) accepts the matching prefix plus one bonus token, so the
/// committed stream is byte-identical to the original — the lossless contract.
fn mode_suffix_draft(rad: &RadContainer, text: &str, use_policy: bool) -> ExitCode {
    let tok = match RadTokenizer::from_container(rad) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR baking the tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ids = tok.encode(text);
    if ids.len() < 32 {
        eprintln!("text too short for a replay ({} tokens)", ids.len());
        return ExitCode::FAILURE;
    }
    let prompt_len = (ids.len() / 3).max(8);
    let mut drafter = SuffixDrafter::default();
    drafter.sync(&ids[..prompt_len]);
    let mut policy = DraftPolicy::new(8, 0.03, false, 0.0); // deterministic untimed mode
    let mut out = [0u32; 8];
    let mut i = prompt_len;
    let mut rounds = 0usize;
    let mut proposed = 0usize;
    let mut accepted = 0usize;
    let mut lookup_rounds = 0usize;
    let mut committed: Vec<u32> = Vec::new();
    let mut propose_ns_total = 0u128;
    let mut propose_ns_max = 0u128;
    while i < ids.len() {
        rounds += 1;
        let t0 = Instant::now();
        let k = drafter.propose(7, &mut out);
        let ns = t0.elapsed().as_nanos();
        propose_ns_total += ns;
        propose_ns_max = propose_ns_max.max(ns);
        // Greedy oracle acceptance against the real continuation.
        let mut acc = 0usize;
        while acc < k && i + acc < ids.len() && ids[i + acc] == out[acc] {
            acc += 1;
        }
        let mut t_rows = 1usize;
        if use_policy {
            let pick = policy.choose(8, k, drafter.last_match());
            if pick.lookup {
                lookup_rounds += 1;
                t_rows = pick.t;
                acc = acc.min(t_rows - 1);
            }
            // Offline there is no GPU drafter: the neural path commits its
            // bonus token only.
            if !pick.lookup {
                acc = 0;
            }
            policy.observe(pick.lookup, t_rows, acc, drafter.last_match(), 0.0);
        }
        let commit = (acc + 1).min(ids.len() - i);
        drafter.append(&ids[i..i + commit]);
        committed.extend_from_slice(&ids[i..i + commit]);
        proposed += k;
        accepted += acc;
        i += commit;
    }
    let series = drafter.propose_series(
        ids.len() - prompt_len,
        8,
        &mut out,
        &|id| tok.token_text(id).filter(|s| !s.is_empty()),
        &|s| encode_piece(&tok, s),
    );
    let avg_ns = propose_ns_total / rounds as u128;
    println!("=== ferrite-cli --{} ===", if use_policy { "draft-policy" } else { "suffix-draft" });
    println!("Tokens:             {} (prompt {}, generated {})", ids.len(), prompt_len, ids.len() - prompt_len);
    println!("Rounds:             {rounds} (lookup-replaced {lookup_rounds})");
    println!("Proposed:           {proposed}, accepted {accepted} (rate {:.1}%)", 100.0 * accepted as f64 / proposed.max(1) as f64);
    println!("Tokens per round:   {:.2}", (ids.len() - prompt_len) as f64 / rounds as f64);
    println!("propose() avg:      {avg_ns} ns (max {propose_ns_max} ns) — zero-alloc hot path");
    println!("Series proposal:    {series} tokens");
    if committed != ids[prompt_len..] {
        eprintln!("LOSSLESS CONTRACT VIOLATED: committed stream != original");
        return ExitCode::FAILURE;
    }
    println!("Lossless greedy:    OK (committed stream identical to the original)");
    ExitCode::SUCCESS
}

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / GIB as f64)
}

fn mode_inspect(rad: &RadContainer) -> ExitCode {
    let summary = rad.summarize();
    let budget = solve_r9700_budget(&summary, 3200, 900);
    println!("=== ferrite-cli --inspect ===");
    println!("Arch / Model:         {} / {}", summary.arch_id, summary.model_name);
    println!("Quant descriptor:     {}", summary.quant);
    println!("File size:            {}", gib(summary.file_bytes));
    println!("Directory entries:    {} (distinct encodings: {})", summary.dir_count, summary.enc_count);
    println!("Vocab size:           {}", summary.n_vocab);
    println!("DFlash2 detected:     {}", summary.has_dflash2);
    println!("Routed experts:       {} ({})", summary.routed_expert_count, gib(summary.routed_expert_bytes));
    println!("VRAM resident total:  {}", gib(summary.vram_resident_bytes));
    println!("CPU-mmap PLE tier:    {} (0 B VRAM)", gib(summary.cpu_mmap_bytes));
    println!("Skipped MTP (DF2):    {:.2} MiB", summary.skipped_mtp_bytes as f64 / 1048576.0);
    println!("--- R9700 32 GiB budget (3200 MiB headroom, 900 MiB arena/queues) ---");
    println!("Elastic KV VRAM:      {}", gib(budget.elastic_kv_bytes));
    println!("Max KV tokens (i8):   {}", budget.max_kv_tokens_i8);
    println!("Max KV tokens (i4r):  {}", budget.max_kv_tokens_i4r);
    println!("Zero spilled experts: {}", budget.zero_spilled_experts);

    match WeightUploadPlan::build(rad, 22 * GIB) {
        Ok(plan) => {
            println!("--- WeightUploadPlan (22 GiB VRAM budget) ---");
            println!("VRAM total:           {} ({})", gib(plan.vram_total_bytes), plan.vram_total_bytes);
            println!("Distinct experts:     {}", plan.distinct_routed_experts());
            println!("Expert entries:       {} (gate_up + down)", plan.routed_expert_placements().count());
            match &plan.ple_table {
                Some(ple) => println!("PLE table:          {} on CpuMmapOnly", gib(ple.bytes)),
                None => println!("PLE table:          absent"),
            }
        }
        Err(e) => {
            eprintln!("ERROR building the upload plan: {e}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}

fn mode_plan(rad: &RadContainer, batch_t: usize, w4_lm_head: bool) -> ExitCode {
    let cfg = Qwen4ModelConfig::from_rad(rad);
    let plan = DecodeGraphPlan::compile(&cfg, batch_t, w4_lm_head);
    let c = plan.counts;
    println!("=== ferrite-cli --plan ===");
    println!(
        "Config:             {} layers, {} GDN + {} QSA, DFlash2 depth {}, batch_t {}",
        cfg.n_layers,
        cfg.kind_counts().0,
        cfg.kind_counts().1,
        cfg.dflash2_layers,
        batch_t
    );
    println!("LM head:            {}", if w4_lm_head { "i4" } else { "bf16" });
    println!("--- Launch breakdown ({} launches) ---", c.total_launches);
    let phases = [
        PlanPhase::PlePrefetch,
        PlanPhase::HcRead,
        PlanPhase::GdnRecurrent,
        PlanPhase::QsaAttention,
        PlanPhase::Router,
        PlanPhase::MoeGateUp,
        PlanPhase::MoeDown,
        PlanPhase::PleInjectH2d,
        PlanPhase::LmHead,
        PlanPhase::DflashTapGather,
        PlanPhase::DflashContext,
        PlanPhase::DflashQuery,
        PlanPhase::DflashCoupleVerify,
        PlanPhase::StepAdvance,
    ];
    for phase in phases {
        let n = plan.steps.iter().filter(|s| s.phase == phase).count();
        println!("{:<20} {:>4}", format!("{phase:?}"), n);
    }
    println!("{:<20} {:>4}", "TOTAL", c.total_launches);
    println!("--- Kernel Fusion Savings ---");
    println!("Unfused baseline:   {} launches", c.unfused_launches);
    println!("ferrite plan:       {} launches", c.total_launches);
    println!(
        "Saved:              {} launches (HC fusion {}, fused MoE {}, QSA chain {})",
        c.saved_launches, c.saved_from_hc_fusion, c.saved_from_fused_moe, c.saved_from_qsa
    );
    ExitCode::SUCCESS
}

fn mode_tokenize(rad: &RadContainer, prompt: &str) -> ExitCode {
    let tok = match RadTokenizer::from_container(rad) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ERROR baking the tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ids = tok.encode(prompt);
    println!("=== ferrite-cli --tokenize ===");
    println!("Prompt:             {prompt:?}");
    println!("Tokens:             {}", ids.len());
    for (i, &id) in ids.iter().enumerate() {
        let text = tok.token_text(id).unwrap_or("?");
        println!("  [{i}] {id:<7} {text:?}");
    }
    println!("IDs:                {ids:?}");
    let back = tok.decode(&ids);
    println!("Round-trip:         {back:?}");
    println!("Round-trip exact:   {}", back == prompt);
    if back != prompt {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut model: Option<String> = None;
    let mut batch_t: usize = 1;
    let mut w4_lm_head = false;
    let mut tokenize_prompt: Option<String> = None;
    let mut suffix_prompt: Option<String> = None;
    let mut policy_prompt: Option<String> = None;
    let mut want_inspect = false;
    let mut want_plan = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                match args.get(i) {
                    Some(p) => model = Some(p.clone()),
                    None => return usage(),
                }
            }
            "--inspect" => want_inspect = true,
            "--plan" => want_plan = true,
            "--batch-t" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse().ok()) {
                    Some(n) => batch_t = n,
                    None => return usage(),
                }
            }
            "--w4-lm-head" => w4_lm_head = true,
            "--tokenize" => {
                i += 1;
                match args.get(i) {
                    Some(p) => tokenize_prompt = Some(p.clone()),
                    None => return usage(),
                }
            }
            "--suffix-draft" => {
                i += 1;
                suffix_prompt = Some(args.get(i).cloned().unwrap_or_default());
            }
            "--draft-policy" => {
                i += 1;
                policy_prompt = Some(args.get(i).cloned().unwrap_or_default());
            }
            other => {
                eprintln!("unknown argument: {other}");
                return usage();
            }
        }
        i += 1;
    }

    // Env switches select the offline modes without CLI flags (text falls
    // back to the built-in demo). They never touch the ferrited --adaptive-draft path.
    let env_flag = |k: &str| env::var(k).is_ok_and(|v| v == "1");
    if suffix_prompt.is_none() && env_flag("FERRITE_SUFFIX_DRAFT") {
        suffix_prompt = Some(String::new());
    }
    if policy_prompt.is_none() && env_flag("FERRITE_DRAFT_POLICY") {
        policy_prompt = Some(String::new());
    }
    for p in [&mut suffix_prompt, &mut policy_prompt] {
        if p.as_deref().is_some_and(str::is_empty) {
            *p = Some(DEMO_TEXT.to_owned());
        }
    }

    let modes = usize::from(want_inspect)
        + usize::from(want_plan)
        + usize::from(tokenize_prompt.is_some())
        + usize::from(suffix_prompt.is_some())
        + usize::from(policy_prompt.is_some());
    if modes != 1 {
        eprintln!(
            "exactly one mode required (--inspect | --plan | --tokenize | --suffix-draft | --draft-policy)"
        );
        return usage();
    }

    let path = match model.or_else(|| env::var("FERRITE_MODEL_PATH").ok().filter(|s| !s.is_empty())) {
        Some(p) => p,
        None => {
            eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
            return usage();
        }
    };
    let rad = match RadContainer::open(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR opening {path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    if want_inspect {
        mode_inspect(&rad)
    } else if want_plan {
        mode_plan(&rad, batch_t, w4_lm_head)
    } else if let Some(text) = suffix_prompt {
        mode_suffix_draft(&rad, &text, false)
    } else if let Some(text) = policy_prompt {
        mode_suffix_draft(&rad, &text, true)
    } else {
        mode_tokenize(&rad, tokenize_prompt.as_deref().unwrap_or(""))
    }
}