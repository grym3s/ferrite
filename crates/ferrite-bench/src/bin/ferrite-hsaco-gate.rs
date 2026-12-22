//! Automated `gfx1201` HSACO Zero-Private-Segment / Zero-VGPR-Spill Gate.
//!
//! Unbundles every HSACO in `ferrite_kernels::GFX1201_BUNDLES`, parses AMDGPU ELF notes via
//! `llvm-readelf -n`, and fails closed if any expected kernel is missing or has
//! `.private_segment_fixed_size != 0` or `.vgpr_spill_count != 0`.

use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

use ferrite_kernels::GFX1201_BUNDLES;

#[derive(Default, Debug)]
struct KernelStats {
    vgpr: Option<u64>,
    sgpr: Option<u64>,
    lds: Option<u64>,
    private_bytes: Option<u64>,
    vgpr_spills: Option<u64>,
    sgpr_spills: Option<u64>,
}

fn find_llvm_tool(tool: &str) -> PathBuf {
    let rocm = env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm/core-10.1"));
    let p = rocm.join("lib/llvm/bin").join(tool);
    if p.is_file() {
        p
    } else {
        PathBuf::from(tool)
    }
}

fn parse_amdgpu_notes(text: &str) -> BTreeMap<String, KernelStats> {
    let mut map = BTreeMap::new();
    let mut in_kernels = false;
    let mut cur_name: Option<String> = None;
    let mut cur = KernelStats::default();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed == "amdhsa.kernels:" {
            in_kernels = true;
            continue;
        }
        if !in_kernels {
            continue;
        }
        if line.starts_with("  - ") {
            if let Some(prev) = cur_name.take() {
                map.insert(prev, std::mem::take(&mut cur));
            } else {
                cur = KernelStats::default();
            }
        }
        let field = trimmed.strip_prefix("- ").unwrap_or(trimmed).trim();
        if let Some(rest) = field.strip_prefix(".name:") {
            cur_name = Some(rest.trim().trim_matches('\'').trim_matches('"').to_owned());
        } else if let Some(v) = field.strip_prefix(".vgpr_count:") {
            cur.vgpr = v.trim().parse().ok();
        } else if let Some(v) = field.strip_prefix(".sgpr_count:") {
            cur.sgpr = v.trim().parse().ok();
        } else if let Some(v) = field.strip_prefix(".group_segment_fixed_size:") {
            cur.lds = v.trim().parse().ok();
        } else if let Some(v) = field.strip_prefix(".private_segment_fixed_size:") {
            cur.private_bytes = v.trim().parse().ok();
        } else if let Some(v) = field.strip_prefix(".vgpr_spill_count:") {
            cur.vgpr_spills = v.trim().parse().ok();
        } else if let Some(v) = field.strip_prefix(".sgpr_spill_count:") {
            cur.sgpr_spills = v.trim().parse().ok();
        }
    }
    if let Some(prev) = cur_name {
        map.insert(prev, cur);
    }
    map
}

fn inspect_bundle(bundler: &Path, readelf: &Path, hsaco: &str, idx: usize) -> Result<BTreeMap<String, KernelStats>, String> {
    let tmp = env::temp_dir().join(format!("ferrite_unbundled_{idx}_{}.elf", std::process::id()));
    let unbundle = Command::new(bundler)
        .arg("--unbundle")
        .arg("--type=o")
        .arg("--targets=hipv4-amdgcn-amd-amdhsa--gfx1201")
        .arg(format!("--input={hsaco}"))
        .arg(format!("--output={}", tmp.display()))
        .output()
        .map_err(|e| format!("failed to run clang-offload-bundler: {e}"))?;
    if !unbundle.status.success() {
        return Err(format!(
            "clang-offload-bundler failed for {hsaco}: {}",
            String::from_utf8_lossy(&unbundle.stderr)
        ));
    }
    let notes = Command::new(readelf)
        .arg("-n")
        .arg(&tmp)
        .output()
        .map_err(|e| format!("failed to run llvm-readelf: {e}"))?;
    let _ = std::fs::remove_file(&tmp);
    if !notes.status.success() {
        return Err(format!(
            "llvm-readelf failed for {hsaco}: {}",
            String::from_utf8_lossy(&notes.stderr)
        ));
    }
    Ok(parse_amdgpu_notes(&String::from_utf8_lossy(&notes.stdout)))
}

fn main() -> ExitCode {
    let bundler = find_llvm_tool("clang-offload-bundler");
    let readelf = find_llvm_tool("llvm-readelf");
    let mut total_checked = 0usize;
    let mut failures = 0usize;

    println!("=== ferrite gfx1201 ZERO-SPILL HSACO GATE ===");
    for (idx, spec) in GFX1201_BUNDLES.iter().enumerate() {
        let Some(path) = spec.hsaco_path else {
            eprintln!("FAIL [{}]: HSACO was not compiled (missing ROCm 10.1 compiler)", spec.bundle_name);
            return ExitCode::FAILURE;
        };
        let stats = match inspect_bundle(&bundler, &readelf, path, idx) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("FAIL [{}]: {err}", spec.bundle_name);
                return ExitCode::FAILURE;
            }
        };
        for &kname in spec.expected_kernels {
            total_checked += 1;
            let Some(st) = stats.get(kname) else {
                eprintln!("FAIL [{}]: expected kernel `{kname}` missing from HSACO", spec.bundle_name);
                failures += 1;
                continue;
            };
            let priv_b = st.private_bytes.unwrap_or(u64::MAX);
            let vgpr_sp = st.vgpr_spills.unwrap_or(0);
            let sgpr_sp = st.sgpr_spills.unwrap_or(0);
            let ok = priv_b == 0 && vgpr_sp == 0 && sgpr_sp == 0;
            println!(
                "  {} {:<36} vgpr={:<3} sgpr={:<3} lds={:<5}B priv={}B vgpr_spill={} sgpr_spill={}",
                if ok { "PASS" } else { "FAIL" },
                kname,
                st.vgpr.unwrap_or(0),
                st.sgpr.unwrap_or(0),
                st.lds.unwrap_or(0),
                priv_b,
                vgpr_sp,
                sgpr_sp
            );
            if !ok {
                failures += 1;
            }
        }
    }

    if failures == 0 {
        println!("GATE PASS: {total_checked}/{total_checked} gfx1201 kernels report 0 B private segment and 0 VGPR/SGPR spills.");
        ExitCode::SUCCESS
    } else {
        eprintln!("GATE FAIL: {failures}/{total_checked} kernels violated zero-spill invariant.");
        ExitCode::FAILURE
    }
}
