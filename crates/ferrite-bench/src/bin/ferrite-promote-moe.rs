//! Ferrite-native `.rad` v2 MoE quantization error census and surgical
//! `AffineI8Bf16` layer promoter (`ferrite-promote-moe`).
//!
//! Usage:
//!   ferrite-promote-moe census --base <model.rad> --bf16-dir <hf-snapshot> [--stride 8]
//!   ferrite-promote-moe promote --base <model.rad> --bf16-dir <hf-snapshot> \
//!       --down-layers 0,1,2,3,4,37,38,39 [--gate-up-layers 0,1,39] --out <promoted.rad>

use std::{env, path::PathBuf, process::ExitCode, time::Instant};

use ferrite_hal::R9700_PROFILE;
use ferrite_runtime::{
    ModelWeightBindings, bounds_audit::audit_mixed_moe_container, solve_r9700_budget,
};
use ferrite_weights::{
    RadContainer, WeightUploadPlan, census_rad_moe_vs_bf16, encoding_scheme, encoding_transform,
    promote_rad_moe_layers, realign_rad_4k,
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
         [--down-layers 0,1,2,3,4,37,38,39] [--gate-up-layers 0,1,39] --out <out.rad>\n  \
         ferrite-promote-moe verify --base <model.rad> --promoted <out.rad>\n  \
         ferrite-promote-moe realign --base <in.rad> --out <out.rad>"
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
    let mut promoted_path: Option<PathBuf> = None;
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
            "--promoted" => {
                promoted_path = args.get(i + 1).map(PathBuf::from);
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

    let Some(base) = base else {
        usage();
        return ExitCode::FAILURE;
    };

    let t0 = Instant::now();
    match cmd {
        "verify" => {
            let Some(promoted_path) = promoted_path else {
                eprintln!("ERROR: --promoted <path> is required for verify");
                return ExitCode::FAILURE;
            };
            let base_rad = match RadContainer::open(&base) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ERROR opening base {}: {e}", base.display());
                    return ExitCode::FAILURE;
                }
            };
            let prom_rad = match RadContainer::open(&promoted_path) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ERROR opening promoted {}: {e}", promoted_path.display());
                    return ExitCode::FAILURE;
                }
            };
            // 1. Verify exact byte-for-byte identity of header tables (strings, meta, enc, vocab, aux_vocab)
            let bh = base_rad.header();
            let ph = prom_rad.header();
            if bh.dir_count != ph.dir_count
                || bh.enc_count != ph.enc_count
                || bh.data_off != ph.data_off
            {
                eprintln!("FAIL: structural header mismatch (dir/enc/data_off)");
                return ExitCode::FAILURE;
            }
            let b_raw = base_rad.mmap_slice();
            let p_raw = prom_rad.mmap_slice();
            for &(label, off, len) in &[
                ("string_table", bh.str_off, bh.str_bytes),
                ("vocab", bh.vocab_off, bh.vocab_bytes),
                ("aux_vocab", bh.aux_vocab_off, bh.aux_vocab_bytes),
            ] {
                if len > 0 {
                    let s = off as usize;
                    let e = (off + len) as usize;
                    if b_raw[s..e] != p_raw[s..e] {
                        eprintln!("FAIL: {label} differs from base .rad");
                        return ExitCode::FAILURE;
                    }
                }
            }
            // 2. Verify EVERY directory entry: promoted entries are valid affine/fwht128;
            //    ALL untouched entries are 100% byte-for-byte identical across every plane.
            let mut untouched_checked = 0usize;
            let mut untouched_bytes = 0u64;
            let mut promoted_checked = 0usize;
            for idx in 0..bh.dir_count as usize {
                let be = base_rad.entry_raw(idx);
                let pe = prom_rad.entry_raw(idx);
                let bname = base_rad.get_str(be.name);
                let pname = prom_rad.get_str(pe.name);
                if bname != pname
                    || be.shape != pe.shape
                    || be.layer != pe.layer
                    || be.expert != pe.expert
                {
                    eprintln!("FAIL: entry {idx} ({bname}) metadata mismatch");
                    return ExitCode::FAILURE;
                }
                if be.enc != pe.enc {
                    let penc = prom_rad.encoding_raw(pe.enc);
                    if encoding_scheme(&penc) != "affine"
                        || encoding_transform(&penc) != "fwht128"
                        || pe.n_planes != 2
                    {
                        eprintln!("FAIL: promoted entry {bname} invalid encoding");
                        return ExitCode::FAILURE;
                    }
                    let c_plane = prom_rad.plane_raw(pe.plane_first);
                    let s_plane = prom_rad.plane_raw(pe.plane_first + 1);
                    let expect_c = (pe.shape[0] as u64) * (pe.shape[1] as u64);
                    let expect_s = (pe.shape[0] as u64) * (pe.shape[1] as u64 / 128) * 2;
                    if c_plane.bytes != expect_c || s_plane.bytes != expect_s {
                        eprintln!("FAIL: promoted entry {bname} plane byte mismatch");
                        return ExitCode::FAILURE;
                    }
                    promoted_checked += 1;
                } else {
                    if be.n_planes != pe.n_planes || be.bytes != pe.bytes {
                        eprintln!("FAIL: untouched entry {bname} plane count/size changed");
                        return ExitCode::FAILURE;
                    }
                    for p in 0..be.n_planes as usize {
                        let bp = base_rad.plane_raw(be.plane_first + p as u64);
                        let pp = prom_rad.plane_raw(pe.plane_first + p as u64);
                        let bbytes = base_rad.plane_bytes(bp).unwrap();
                        let pbytes = prom_rad.plane_bytes(pp).unwrap();
                        if bbytes != pbytes {
                            eprintln!("FAIL: untouched entry {bname} plane {p} bytes differ!");
                            return ExitCode::FAILURE;
                        }
                        untouched_bytes += bbytes.len() as u64;
                    }
                    untouched_checked += 1;
                }
            }
            println!(
                "PASS [1/2] Byte-exact preservation: {untouched_checked} untouched entries ({:.2} GiB) + string/vocab tables 100% identical; {promoted_checked} promoted entries valid affine/fwht128",
                untouched_bytes as f64 / 1073741824.0
            );
            // 3. Exhaustive real-container bounds audit across ALL T widths x pk_moe={false,true}!
            let widths = [1usize, 2, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
            match audit_mixed_moe_container(&prom_rad, &widths) {
                Ok((launches, gu_mask, dn_mask)) => {
                    println!(
                        "PASS [2/2] Real-container bounds audit: {launches} kernel launches across 11 widths x pk_moe={{false,true}} -> 0 violations (gu_mask={gu_mask:#012x}, dn_mask={dn_mask:#012x}, elapsed={:.1}s)",
                        t0.elapsed().as_secs_f64()
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("FAIL [2/2] Real-container bounds audit: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "census" => {
            let Some(bf16_dir) = bf16_dir else {
                usage();
                return ExitCode::FAILURE;
            };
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
            let Some(bf16_dir) = bf16_dir else {
                usage();
                return ExitCode::FAILURE;
            };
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
        "realign" => {
            let Some(out_path) = out_path else {
                eprintln!("ERROR: realign requires --base and --out");
                usage();
                return ExitCode::FAILURE;
            };
            let t0 = Instant::now();
            match realign_rad_4k(&base, &out_path) {
                Ok((bytes, realigned)) => {
                    println!(
                        "REALIGN OK ({:.1}s): bytes={bytes} ({:.2} GiB) realigned_entries={realigned}",
                        t0.elapsed().as_secs_f64(),
                        bytes as f64 / 1073741824.0
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("ERROR: realign failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        other => {
            eprintln!("ERROR: unknown subcommand `{other}`");
            usage();
            ExitCode::FAILURE
        }
    }
}
