use std::{env, path::PathBuf, process::Command};

const KERNELS: [(&str, &str); 28] = [
    (
        "../../kernels/hip/gfx1201/ferrite_step_advance.hip",
        "ferrite_step_advance.hsaco|FERRITE_STEP_ADVANCE_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_router_topk.hip",
        "ferrite_router_topk.hsaco|FERRITE_ROUTER_TOPK_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_gdn_recurrent.hip",
        "ferrite_gdn_recurrent.hsaco|FERRITE_GDN_RECURRENT_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_moe_iqr_fused.hip",
        "ferrite_moe_iqr_fused.hsaco|FERRITE_MOE_IQR_FUSED_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_attn_qsa_decode.hip",
        "ferrite_attn_qsa_decode.hsaco|FERRITE_ATTN_QSA_DECODE_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_dflash2.hip",
        "ferrite_dflash2.hsaco|FERRITE_DFLASH2_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_hc_norm_quant.hip",
        "ferrite_hc_norm_quant.hsaco|FERRITE_HC_NORM_QUANT_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_wmma_moe.hip",
        "ferrite_wmma_moe.hsaco|FERRITE_WMMA_MOE_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_wmma_fp8_gemm.hip",
        "ferrite_wmma_fp8_gemm.hsaco|FERRITE_WMMA_FP8_GEMM_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_qsa_usel_prefill.hip",
        "ferrite_qsa_usel_prefill.hsaco|FERRITE_QSA_USEL_PREFILL_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_lm_head.hip",
        "ferrite_lm_head.hsaco|FERRITE_LM_HEAD_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_qknorm_rope_kv.hip",
        "ferrite_qknorm_rope_kv.hsaco|FERRITE_QKNORM_ROPE_KV_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_gdn_conv_scan.hip",
        "ferrite_gdn_conv_scan.hsaco|FERRITE_GDN_CONV_SCAN_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_wmma_moe_down.hip",
        "ferrite_wmma_moe_down.hsaco|FERRITE_WMMA_MOE_DOWN_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_dense_trunk.hip",
        "ferrite_dense_trunk.hsaco|FERRITE_DENSE_TRUNK_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_wmma_moe_grouped.hip",
        "ferrite_wmma_moe_grouped.hsaco|FERRITE_WMMA_MOE_GROUPED_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_dflash2_drafter.hip",
        "ferrite_dflash2_drafter.hsaco|FERRITE_DFLASH2_DRAFTER_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_ple_gpu.hip",
        "ferrite_ple_gpu.hsaco|FERRITE_PLE_GPU_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_moe_trellis_grouped_exact.hip",
        "ferrite_moe_trellis_grouped_exact.hsaco|FERRITE_MOE_TRELLIS_GROUPED_EXACT_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_perf_fused.hip",
        "ferrite_perf_fused.hsaco|FERRITE_PERF_FUSED_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_qsa_indexer.hip",
        "ferrite_qsa_indexer.hsaco|FERRITE_QSA_INDEXER_HSACO",
    ),
    (
        "../../kernels/hip/gfx1201/ferrite_gdn_chunk_wy.hip",
        "ferrite_gdn_chunk_wy.hsaco|FERRITE_GDN_CHUNK_WY_HSACO",
    ),
    // Ferrite v0.3 Tier 2 — the on-device LoRA side branch (two-GEMV
    // apply over the FWHT-128-precomputed A_rot / B_rot planes).
    (
        "../../kernels/hip/gfx1201/ferrite_lora_side_branch.hip",
        "ferrite_lora_side_branch.hsaco|FERRITE_LORA_SIDE_BRANCH_HSACO",
    ),
    // Module #2: Direct-HIP RDNA 4 hardware BVH8 RT-QSA block indexer.
    (
        "../../kernels/hip/gfx1201/ferrite_rt_qsa_bvh8.hip",
        "ferrite_rt_qsa_bvh8.hsaco|FERRITE_RT_QSA_BVH8_HSACO",
    ),
    // Module #4A: Native RDNA 4 2:4 structured-sparse SWMMAC FP8 & INT4 GEMM.
    (
        "../../kernels/hip/gfx1201/ferrite_swmmac_24_sparse.hip",
        "ferrite_swmmac_24_sparse.hsaco|FERRITE_SWMMAC_24_SPARSE_HSACO",
    ),
    // Module #3: Zero-PCIe-wall activation-shipped hybrid R9700 <-> Zen 5 MoE bridge.
    (
        "../../kernels/hip/gfx1201/ferrite_hybrid_moe_bridge.hip",
        "ferrite_hybrid_moe_bridge.hsaco|FERRITE_HYBRID_MOE_BRIDGE_HSACO",
    ),
    // Module #4B: Autonomous GPU hardware-doorbell self-enqueuing HSA AQL graph.
    (
        "../../kernels/hip/gfx1201/ferrite_gpu_autonomous_aql.hip",
        "ferrite_gpu_autonomous_aql.hsaco|FERRITE_GPU_AUTONOMOUS_AQL_HSACO",
    ),
    // UD3.5-style per-layer mixed-precision AffineI8Bf16 grouped MoE kernels.
    (
        "../../kernels/hip/gfx1201/ferrite_moe_i8_grouped_exact.hip",
        "ferrite_moe_i8_grouped_exact.hsaco|FERRITE_MOE_I8_GROUPED_EXACT_HSACO",
    ),
];

fn main() {
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-changed=../../kernels/hip/gfx1201/ferrite_common.h");
    for (source, _) in KERNELS {
        println!("cargo:rerun-if-changed={source}");
    }

    let rocm = env::var_os("ROCM_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            for cand in ["/opt/rocm/core-10.1", "/opt/rocm10/core-10.1", "/opt/rocm"] {
                let p = PathBuf::from(cand);
                if p.join("lib/llvm/bin/clang++").is_file() || p.join("bin/hipcc").is_file() {
                    return p;
                }
            }
            PathBuf::from("/opt/rocm/core-10.1")
        });
    let clang = rocm.join("lib/llvm/bin/clang++");
    let hipcc = rocm.join("bin/hipcc");
    let compiler = if clang.is_file() {
        Some(clang)
    } else if hipcc.is_file() {
        Some(hipcc)
    } else {
        None
    };

    let Some(compiler) = compiler else {
        println!(
            "cargo:warning=ROCm 10.1 compiler not found; skipping gfx1201 HSACO build. Build inside a ROCm 10.1 toolchain container or set ROCM_PATH."
        );
        return;
    };

    let gcc_install_dir: Option<PathBuf> = env::var_os("FERRITE_GCC_INSTALL_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            // Clang picks the highest /usr/lib/gcc/<triple>/<N>, which breaks when
            // libgcc-N-dev is installed without matching libstdc++-N-dev headers.
            let gcc_root = PathBuf::from("/usr/lib/gcc/x86_64-linux-gnu");
            let entries = std::fs::read_dir(&gcc_root).ok()?;
            let mut candidates: Vec<(u32, PathBuf)> = entries
                .filter_map(|e| e.ok())
                .filter_map(|e| {
                    let name = e.file_name().into_string().ok()?;
                    let ver: u32 = name.parse().ok()?;
                    let cxx = PathBuf::from("/usr/include/c++").join(&name);
                    if cxx.join("cmath").is_file() {
                        Some((ver, e.path()))
                    } else {
                        None
                    }
                })
                .collect();
            candidates.sort_by_key(|(v, _)| *v);
            candidates.pop().map(|(_, p)| p)
        });

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR set by Cargo"));
    for (source, spec) in KERNELS {
        let (out_name, env_key) = spec.split_once('|').expect("name|env");
        let out = out_dir.join(out_name);
        let mut cmd = Command::new(&compiler);
        cmd.arg("-x")
            .arg("hip")
            .arg("--offload-arch=gfx1201")
            // ROCm 10.1 clang 24 removed --genco; --offload-device-only is mandatory.
            .arg("--offload-device-only")
            .arg("-O2");
        if let Some(ref gcc_dir) = gcc_install_dir {
            cmd.arg(format!("--gcc-install-dir={}", gcc_dir.display()));
        }
        let result = cmd
            .arg("-I../../kernels/hip/gfx1201")
            .arg(source)
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", compiler.display()));

        if !result.status.success() {
            panic!(
                "gfx1201 HSACO build failed for {source} ({}):\n{}\n{}",
                result.status,
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
        }
        println!("cargo:rustc-env={env_key}={}", out.display());
    }
}
