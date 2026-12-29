//! Ferrite-native `.rad` v2 MoE quantization error census and surgical
//! `AffineI8Bf16` layer promoter (`ferrite-promote-moe`).
//!
//! Usage:
//!   ferrite-promote-moe census --base <model.rad> --bf16-dir <hf-snapshot> [--stride 8]
//!   ferrite-promote-moe promote --base <model.rad> --bf16-dir <hf-snapshot> \
//!       --down-layers 0,1,2,3,4,37,38,39 [--gate-up-layers 0,1,39] --out <promoted.rad>

use std::{env, path::PathBuf, process::ExitCode, time::Instant};

use ferrite_hal::R9700_PROFILE;
use ferrite_runtime::{ModelWeightBindings, solve_r9700_budget};
use ferrite_weights::{
    RadContainer, WeightUploadPlan, census_rad_moe_vs_bf16, promote_rad_moe_layers,
};

fn parse_layer_list(raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let v = s
            .parse::<usize>()
            .map_err(|e| format!("invalid layer index `{s}`: {e}"))?;
        out.push(v);
    }
    Ok(out)
}

fn usage() {
    eprintln!(
        "Usage:\n  \
         ferrite-promote-moe census --base <model.rad> --bf16-dir <dir> [--stride 8]\n  \
         ferrite-promote-moe promote --base <model.rad> --bf16-dir <dir> \
         [--down-layers 0,1,2,3,4,37,38,39] [--gate-up-layers 0,1,39] --out <out.rad>"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        usage();
        return ExitCode::FAILURE;
    };

    let mut base: Option<PathBuf> = None;
    let mut bf16_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut down_layers: Vec<usize> = Vec::new();
    let mut gate_up_layers: Vec<usize> = Vec::new();
    let mut stride: usize = 8;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--base" => {
                base = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--bf16-dir" => {
                bf16_dir = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--out" => {
                out_path = args.get(i + 1).map(PathBuf::from);
                i += 2;
            }
            "--down-layers" => {
                let raw = args.get(i + 1).map(String::as_str).unwrap_or("");
                match parse_layer_list(raw) {
                    Ok(v) => down_layers = v,
                    Err(e) => {
                        eprintln!("ERROR: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--gate-up-layers" => {
                let raw = args.get(i + 1).map(String::as_str).unwrap_or("");
                match parse_layer_list(raw) {
                    Ok(v) => gate_up_layers = v,
                    Err(e) => {
                        eprintln!("ERROR: {e}");
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--stride" => {
                stride = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(8);
                i += 2;
            }
            other => {
                eprintln!("ERROR: unknown argument `{other}`");
                usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(base), Some(bf16_dir)) = (base, bf16_dir) else {
        usage();
        return ExitCode::FAILURE;
    };

    let t0 = Instant::now();
    match cmd {
        "census" => {
            let rad = match RadContainer::open(&base) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ERROR opening {}: {e}", base.display());
                    return ExitCode::FAILURE;
                }
            };
            let rows = match census_rad_moe_vs_bf16(&rad, &bf16_dir, stride) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ERROR running census: {e}");
                    return ExitCode::FAILURE;
                }
            };
            println!(
                "=== Ferrite 40-Layer MoE Error Census (stride={stride}, elapsed={:.1}s) ===",
                t0.elapsed().as_secs_f64()
            );
            for r in &rows {
                let kind = if r.is_qsa { "QSA" } else { "GDN" };
                println!(
                    "  L{:02} ({kind}) | gate_up: mean={:.5} max={:.5} | down: mean={:.5} max={:.5}",
                    r.layer, r.gu_mean_rel_l2, r.gu_max_rel_l2, r.dn_mean_rel_l2, r.dn_max_rel_l2
                );
            }
            let mut ranked = rows.clone();
            ranked.sort_by(|a, b| {
                b.dn_mean_rel_l2
                    .partial_cmp(&a.dn_mean_rel_l2)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            println!("Top-8 worst down_proj layers:");
            for r in ranked.iter().take(8) {
                println!(
                    "  L{:02}: down_mean={:.5} down_max={:.5} gu_mean={:.5}",
                    r.layer, r.dn_mean_rel_l2, r.dn_max_rel_l2, r.gu_mean_rel_l2
                );
            }
            ExitCode::SUCCESS
        }
        "promote" => {
            let Some(out_path) = out_path else {
                eprintln!("ERROR: --out <path> is required for promote");
                return ExitCode::FAILURE;
            };
            if down_layers.is_empty() && gate_up_layers.is_empty() {
                eprintln!("ERROR: specify at least one layer in --down-layers or --gate-up-layers");
                return ExitCode::FAILURE;
            }
            let summary = match promote_rad_moe_layers(
                &base,
                &bf16_dir,
                &gate_up_layers,
                &down_layers,
                &out_path,
            ) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR promoting .rad: {e}");
                    return ExitCode::FAILURE;
                }
            };
            // Fail-closed Ferrite load + R9700 32 GiB VRAM & encoding validation!
            let verify_rad = match RadContainer::open(&summary.out_path) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("FAIL-CLOSED: cannot re-open output .rad: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let plan = match WeightUploadPlan::build(&verify_rad, R9700_PROFILE.vram_bytes) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("FAIL-CLOSED: R9700 upload plan failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let n_layers = verify_rad.meta_int("n_layers").unwrap_or(40) as usize;
            let bindings = match ModelWeightBindings::from_upload_plan_with_rad(
                &plan,
                &verify_rad,
                0x1_0000_0000,
                n_layers,
            ) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("FAIL-CLOSED: Ferrite bindings validation failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let rad_sum = verify_rad.summarize();
            let budget = solve_r9700_budget(&rad_sum, 3200, 900);
            println!("=== Ferrite `.rad` v2 Surgical MoE Promotion Complete ===");
            println!("Output:               {}", summary.out_path.display());
            println!("Elapsed:              {:.1}s", t0.elapsed().as_secs_f64());
            println!(
                "Promoted entries:     {} gate_up + {} down ({} untouched copied)",
                summary.promoted_gate_up_entries,
                summary.promoted_down_entries,
                summary.copied_entries
            );
            println!(
                "Promoted rel_l2:      mean={:.5} max={:.5}",
                summary.mean_promoted_rel_l2, summary.max_promoted_rel_l2
            );
            println!(
                "File size:            {:.2} GiB -> {:.2} GiB",
                summary.base_file_bytes as f64 / 1073741824.0,
                summary.out_file_bytes as f64 / 1073741824.0
            );
            println!(
                "VRAM resident total:  {:.2} GiB (repacked: {:.2} GiB)",
                rad_sum.vram_resident_bytes as f64 / 1073741824.0,
                bindings.total_repacked_vram_bytes as f64 / 1073741824.0
            );
            println!(
                "R9700 KV budget:      {:.2} GiB -> {} tokens (i8) / {} tokens (i4r)",
                budget.elastic_kv_bytes as f64 / 1073741824.0,
                budget.max_kv_tokens_i8,
                budget.max_kv_tokens_i4r
            );
            println!(
                "Resolved i8 masks:    gate_up={:#012x} down={:#012x}",
                bindings.moe_gate_up_i8_mask, bindings.moe_down_i8_mask
            );
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("ERROR: unknown subcommand `{other}`");
            usage();
            ExitCode::FAILURE
        }
    }
}
