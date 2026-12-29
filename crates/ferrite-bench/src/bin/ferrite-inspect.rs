//! Read-only `.rad` v2 container inspector & R9700 32 GiB VRAM budget verifier.

use std::{env, process::ExitCode};

use ferrite_runtime::solve_r9700_budget;
use ferrite_weights::RadContainer;

fn resolve_model_path() -> Result<String, ExitCode> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--model" {
            return match args.get(i + 1) {
                Some(p) if !p.is_empty() => Ok(p.clone()),
                _ => {
                    eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
                    Err(ExitCode::FAILURE)
                }
            };
        }
        if !args[i].starts_with('-') {
            return Ok(args[i].clone());
        }
        i += 1;
    }
    env::var("FERRITE_MODEL_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
            ExitCode::FAILURE
        })
}

fn main() -> ExitCode {
    let path = match resolve_model_path() {
        Ok(p) => p,
        Err(code) => return code,
    };
    let rad = match RadContainer::open(&path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR opening {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let summary = rad.summarize();
    let budget = solve_r9700_budget(&summary, 3200, 900);

    println!("=== ferrite .rad v2 Inspection ===");
    println!("Path:                 {path}");
    println!("Arch / Model:         {} / {}", summary.arch_id, summary.model_name);
    println!("Quant descriptor:     {}", summary.quant);
    println!("File size:            {:.2} GiB ({} bytes)", summary.file_bytes as f64 / 1073741824.0, summary.file_bytes);
    println!("Directory entries:    {} (distinct encodings: {})", summary.dir_count, summary.enc_count);
    println!("Vocab size:           {}", summary.n_vocab);
    println!("DFlash2 detected:     {} ({:.2} MiB)", summary.has_dflash2, summary.dflash2_bytes as f64 / 1048576.0);
    println!("Vision tower:         {:.2} MiB", summary.vision_bytes as f64 / 1048576.0);
    println!("Routed experts:       {} ({:.2} GiB)", summary.routed_expert_count, summary.routed_expert_bytes as f64 / 1073741824.0);
    // Report any per-layer promoted AffineI8Bf16 routed MoE families.
    let n_layers = rad.meta_int("n_layers").unwrap_or(40) as usize;
    let mut gu_i8_layers = Vec::new();
    let mut dn_i8_layers = Vec::new();
    for l in 0..n_layers {
        if let Some(ev) = rad.entry_by_name(&format!("blk.{l}.ffn_gate_up_exps.0.weight"))
            && ev.scheme == "affine"
        {
            gu_i8_layers.push(l);
        }
        if let Some(ev) = rad.entry_by_name(&format!("blk.{l}.ffn_down_exps.0.weight"))
            && ev.scheme == "affine"
        {
            dn_i8_layers.push(l);
        }
    }
    if !gu_i8_layers.is_empty() || !dn_i8_layers.is_empty() {
        println!(
            "Promoted i8 MoE:      gate_up={:?} ({} layers), down={:?} ({} layers)",
            gu_i8_layers,
            gu_i8_layers.len(),
            dn_i8_layers,
            dn_i8_layers.len()
        );
    }
    println!("CPU-mmap PLE tier:    {:.2} GiB (0 B VRAM!)", summary.cpu_mmap_bytes as f64 / 1073741824.0);
    println!("Skipped MTP (DF2):    {:.2} MiB", summary.skipped_mtp_bytes as f64 / 1048576.0);
    println!("VRAM resident total:  {:.2} GiB", summary.vram_resident_bytes as f64 / 1073741824.0);
    println!("--- R9700 32 GiB Budget (3200 MiB headroom, 900 MiB arena/queues) ---");
    println!("Zero spilled experts: {}", budget.zero_spilled_experts);
    println!("Elastic KV VRAM:      {:.2} GiB", budget.elastic_kv_bytes as f64 / 1073741824.0);
    println!("Max KV tokens (i8):   {} tokens", budget.max_kv_tokens_i8);
    println!("Max KV tokens (i4r):  {} tokens", budget.max_kv_tokens_i4r);

    // Print key model geometry metadata keys
    for key in [
        "n_layers",
        "n_embd",
        "n_head",
        "n_head_kv",
        "head_dim",
        "n_expert",
        "n_expert_used",
        "text_config.hc_count",
        "text_config.linear_num_key_heads",
        "text_config.linear_num_value_heads",
    ] {
        if let Some(v) = rad.meta_int(key) {
            println!("meta[{key}] = {v}");
        }
    }
    ExitCode::SUCCESS
}
