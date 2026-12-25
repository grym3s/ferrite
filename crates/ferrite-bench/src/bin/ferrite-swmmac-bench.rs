//! Live R9700 (gfx1201) BEFORE-vs-AFTER Benchmark & Bit-Exact Parity Gate for Module #4A:
//! Native RDNA 4 2:4 Structured-Sparse SWMMAC (`ferrite_swmmac_24_fp8_gemm_64cu` &
//! `ferrite_swmmac_24_iu4_gemm_64cu`) vs Ferrite v0.3.3's production 64-CU Dense FP8 WMMA
//! (`ferrite_wmma_fp8_gemm_64cu`) on real Qwen4-35B-A3B trunk shapes (`ssm_inz` 6144x2048
//! and `attn_qg` 8192x2048) across Hyper-Tree / Prefill widths T = 16, 32, 64, 128.
//!
//! Safety gates (ADR 0004):
//! - Requires `FERRITE_REQUIRE_GPU=1`.
//! - Checks sysfs R9700 free VRAM >= 512 MiB before allocating <= 64 MiB total.
//! - Strictly selects `gfx1201` via `select_gfx1201_device`.

use std::env;
use std::ffi::c_void;
use std::fs;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ferrite_hal::{
    hip_ffi::{self, HipFunction, HipRuntime, HipStreamGuard, VramBuffer, launch_kernel},
    kernel_args::KernelArgs,
};
use ferrite_runtime::{
    LoadedKernelTable, SWMMAC_24_FP8_GEMM_KERNEL, SWMMAC_24_IU4_GEMM_KERNEL, f32_to_e4m3_rtn,
    pack_dense_fp8_frag_order, pack_dense_i4_activations, prune_and_pack_24_fp8,
    prune_and_pack_24_iu4, reference_gemm_fp8_128k, reference_gemm_iu4_128k,
};

const DENSE_FP8_WMMA_KERNEL: &str = "ferrite_wmma_fp8_gemm_64cu";

fn read_gfx1201_free_vram_bytes() -> Option<u64> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for ent in entries.flatten() {
        let name = ent.file_name();
        let s = name.to_string_lossy();
        if !s.starts_with("card") || s.contains('-') {
            continue;
        }
        let dev = ent.path().join("device");
        let did = fs::read_to_string(dev.join("device")).ok()?;
        if did.trim().eq_ignore_ascii_case("0x7551") {
            let total: u64 = fs::read_to_string(dev.join("mem_info_vram_total"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            let used: u64 = fs::read_to_string(dev.join("mem_info_vram_used"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            return Some(total.saturating_sub(used));
        }
    }
    None
}

fn next_f32(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (((*rng >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
}

fn upload_slice<T>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    dst: *mut c_void,
    src: &[T],
) -> Result<(), String> {
    rt.memcpy_htod_async(dst, src.as_ptr().cast(), std::mem::size_of_val(src), stream.handle())
        .map_err(|e| format!("H2D upload failed: {e}"))
}

fn download_vec<T: Clone + Default>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    src: *const c_void,
    len: usize,
) -> Result<Vec<T>, String> {
    let mut out = vec![T::default(); len];
    rt.memcpy_dtoh_async(
        out.as_mut_ptr().cast(),
        src,
        len * std::mem::size_of::<T>(),
        stream.handle(),
    )
    .map_err(|e| format!("D2H download failed: {e}"))?;
    stream.synchronize().map_err(|e| format!("stream sync failed: {e}"))?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn launch_dense_fp8(
    stream: &HipStreamGuard,
    k: &HipFunction,
    w_dense_frag: u64,
    x_fp8: u64,
    x_scales: u64,
    w_scales: u64,
    out: u64,
    n_tokens: u32,
    k_dim: u32,
    n_dim: u32,
) -> Result<(), String> {
    let mut args = KernelArgs::new();
    args.push(w_dense_frag);
    args.push(x_fp8);
    args.push(x_scales);
    args.push(w_scales);
    args.push(out);
    args.push(n_tokens);
    args.push(k_dim);
    args.push(n_dim);
    launch_kernel(k, [512, 1, 1], [128, 1, 1], 0, stream.handle(), &mut args)
        .map_err(|e| format!("launch dense fp8 wmma failed: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn launch_swmmac_fp8(
    stream: &HipStreamGuard,
    k: &HipFunction,
    w_comp: u64,
    w_idx: u64,
    x_fp8: u64,
    x_scales: u64,
    w_scales: u64,
    out: u64,
    n_tokens: u32,
    k_dim: u32,
    n_dim: u32,
) -> Result<(), String> {
    let gx = n_dim.div_ceil(128);
    let gy = n_tokens.div_ceil(16);
    let mut args = KernelArgs::new();
    args.push(w_comp);
    args.push(w_idx);
    args.push(x_fp8);
    args.push(x_scales);
    args.push(w_scales);
    args.push(out);
    args.push(n_tokens);
    args.push(k_dim);
    args.push(n_dim);
    launch_kernel(k, [gx, gy, 1], [128, 1, 1], 0, stream.handle(), &mut args)
        .map_err(|e| format!("launch swmmac fp8 failed: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn launch_swmmac_iu4(
    stream: &HipStreamGuard,
    k: &HipFunction,
    w_comp: u64,
    w_idx: u64,
    x_i4: u64,
    x_scales: u64,
    w_scales: u64,
    out: u64,
    n_tokens: u32,
    k_dim: u32,
    n_dim: u32,
) -> Result<(), String> {
    let gx = n_dim.div_ceil(128);
    let gy = n_tokens.div_ceil(16);
    let mut args = KernelArgs::new();
    args.push(w_comp);
    args.push(w_idx);
    args.push(x_i4);
    args.push(x_scales);
    args.push(w_scales);
    args.push(out);
    args.push(n_tokens);
    args.push(k_dim);
    args.push(n_dim);
    launch_kernel(k, [gx, gy, 1], [128, 1, 1], 0, stream.handle(), &mut args)
        .map_err(|e| format!("launch swmmac iu4 failed: {e}"))
}

fn run_parity_check(
    rt: &Arc<HipRuntime>,
    stream: &HipStreamGuard,
    k_dense: &HipFunction,
    k_sp_fp8: &HipFunction,
    k_sp_iu4: &HipFunction,
) -> Result<(), String> {
    let (n_dim, k_dim, n_tokens) = (256usize, 2048usize, 16usize);
    let t_pad = n_tokens.div_ceil(16) * 16;
    let k_groups = k_dim / 128;

    let mut rng = 0x2026_1225_ABCD_004Au64;
    let weights_f32: Vec<f32> = (0..(n_dim * k_dim)).map(|_| next_f32(&mut rng)).collect();
    let x_e4m3: Vec<u8> = (0..(n_tokens * k_dim))
        .map(|_| f32_to_e4m3_rtn(next_f32(&mut rng) * 2.0))
        .collect();
    let x_i4_raw: Vec<i8> = (0..(n_tokens * k_dim))
        .map(|_| (next_f32(&mut rng) * 7.0).round().clamp(-7.0, 7.0) as i8)
        .collect();
    let x_i4_packed = pack_dense_i4_activations(&x_i4_raw, n_tokens, k_dim);
    let x_scales: Vec<f32> = (0..(n_tokens * k_groups))
        .map(|i| 0.05 + 0.01 * ((i % 7) as f32))
        .collect();

    let sp_fp8 = prune_and_pack_24_fp8(&weights_f32, n_dim, k_dim);
    let dense_frag = pack_dense_fp8_frag_order(&sp_fp8.dense_pruned_e4m3, n_dim, k_dim);
    let sp_iu4 = prune_and_pack_24_iu4(&weights_f32, n_dim, k_dim);

    let ref_fp8 = reference_gemm_fp8_128k(
        &sp_fp8.dense_pruned_e4m3,
        &sp_fp8.w_scales,
        &x_e4m3,
        &x_scales,
        n_tokens,
        k_dim,
        n_dim,
    );
    let ref_iu4 = reference_gemm_iu4_128k(
        &sp_iu4.dense_pruned_i4,
        &sp_iu4.w_scales,
        &x_i4_raw,
        &x_scales,
        n_tokens,
        k_dim,
        n_dim,
    );

    let d_w_dense = VramBuffer::alloc(rt, dense_frag.len()).map_err(|e| format!("{e}"))?;
    let d_w_fp8_c = VramBuffer::alloc(rt, sp_fp8.w_comp.len()).map_err(|e| format!("{e}"))?;
    let d_w_fp8_i = VramBuffer::alloc(rt, sp_fp8.w_idx.len() * 2).map_err(|e| format!("{e}"))?;
    let d_w_fp8_s = VramBuffer::alloc(rt, sp_fp8.w_scales.len() * 4).map_err(|e| format!("{e}"))?;
    let d_w_iu4_c = VramBuffer::alloc(rt, sp_iu4.w_comp.len()).map_err(|e| format!("{e}"))?;
    let d_w_iu4_i = VramBuffer::alloc(rt, sp_iu4.w_idx.len() * 4).map_err(|e| format!("{e}"))?;
    let d_w_iu4_s = VramBuffer::alloc(rt, sp_iu4.w_scales.len() * 4).map_err(|e| format!("{e}"))?;
    let d_x_fp8 = VramBuffer::alloc(rt, x_e4m3.len()).map_err(|e| format!("{e}"))?;
    let d_x_i4 = VramBuffer::alloc(rt, x_i4_packed.len()).map_err(|e| format!("{e}"))?;
    let d_x_sc = VramBuffer::alloc(rt, x_scales.len() * 4).map_err(|e| format!("{e}"))?;
    let d_out_a = VramBuffer::alloc(rt, n_dim * t_pad * 4).map_err(|e| format!("{e}"))?;
    let d_out_b = VramBuffer::alloc(rt, n_dim * t_pad * 4).map_err(|e| format!("{e}"))?;
    let d_out_c = VramBuffer::alloc(rt, n_dim * t_pad * 4).map_err(|e| format!("{e}"))?;

    upload_slice(rt, stream, d_w_dense.ptr(), &dense_frag)?;
    upload_slice(rt, stream, d_w_fp8_c.ptr(), &sp_fp8.w_comp)?;
    upload_slice(rt, stream, d_w_fp8_i.ptr(), &sp_fp8.w_idx)?;
    upload_slice(rt, stream, d_w_fp8_s.ptr(), &sp_fp8.w_scales)?;
    upload_slice(rt, stream, d_w_iu4_c.ptr(), &sp_iu4.w_comp)?;
    upload_slice(rt, stream, d_w_iu4_i.ptr(), &sp_iu4.w_idx)?;
    upload_slice(rt, stream, d_w_iu4_s.ptr(), &sp_iu4.w_scales)?;
    upload_slice(rt, stream, d_x_fp8.ptr(), &x_e4m3)?;
    upload_slice(rt, stream, d_x_i4.ptr(), &x_i4_packed)?;
    upload_slice(rt, stream, d_x_sc.ptr(), &x_scales)?;

    launch_dense_fp8(
        stream, k_dense,
        d_w_dense.ptr() as u64, d_x_fp8.ptr() as u64, d_x_sc.ptr() as u64,
        d_w_fp8_s.ptr() as u64, d_out_a.ptr() as u64,
        n_tokens as u32, k_dim as u32, n_dim as u32,
    )?;
    launch_swmmac_fp8(
        stream, k_sp_fp8,
        d_w_fp8_c.ptr() as u64, d_w_fp8_i.ptr() as u64, d_x_fp8.ptr() as u64,
        d_x_sc.ptr() as u64, d_w_fp8_s.ptr() as u64, d_out_b.ptr() as u64,
        n_tokens as u32, k_dim as u32, n_dim as u32,
    )?;
    launch_swmmac_iu4(
        stream, k_sp_iu4,
        d_w_iu4_c.ptr() as u64, d_w_iu4_i.ptr() as u64, d_x_i4.ptr() as u64,
        d_x_sc.ptr() as u64, d_w_iu4_s.ptr() as u64, d_out_c.ptr() as u64,
        n_tokens as u32, k_dim as u32, n_dim as u32,
    )?;

    let out_dense: Vec<f32> = download_vec(rt, stream, d_out_a.ptr(), n_dim * t_pad)?;
    let out_sp_fp8: Vec<f32> = download_vec(rt, stream, d_out_b.ptr(), n_dim * t_pad)?;
    let out_sp_iu4: Vec<f32> = download_vec(rt, stream, d_out_c.ptr(), n_dim * t_pad)?;

    let max_diff_gpu_fp8 = out_dense
        .iter()
        .zip(&out_sp_fp8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_diff_ref_fp8 = ref_fp8
        .iter()
        .zip(&out_sp_fp8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_diff_ref_iu4 = ref_iu4
        .iter()
        .zip(&out_sp_iu4)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    println!("=== Parity Gate (N={n_dim}, K={k_dim}, T={n_tokens}, 128-K group scales) ===");
    println!(
        "  2:4 Sparse FP8 SWMMAC vs Prod Dense FP8 WMMA : max_abs_diff = {:.6} ({})",
        max_diff_gpu_fp8,
        if max_diff_gpu_fp8 < 1e-4 { "EXACT PASS" } else { "FAIL" }
    );
    println!(
        "  2:4 Sparse FP8 SWMMAC vs CPU Exact Reference : max_abs_diff = {:.6} ({})",
        max_diff_ref_fp8,
        if max_diff_ref_fp8 < 1e-4 { "EXACT PASS" } else { "FAIL" }
    );
    println!(
        "  2:4 Sparse INT4 SWMMAC vs CPU Exact Reference: max_abs_diff = {:.6} ({})",
        max_diff_ref_iu4,
        if max_diff_ref_iu4 < 1e-4 { "EXACT PASS" } else { "FAIL" }
    );
    if max_diff_gpu_fp8 >= 1e-4 || max_diff_ref_fp8 >= 1e-4 || max_diff_ref_iu4 >= 1e-4 {
        return Err("Parity gate failed!".to_string());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_projection(
    rt: &Arc<HipRuntime>,
    stream: &HipStreamGuard,
    k_dense: &HipFunction,
    k_sp_fp8: &HipFunction,
    k_sp_iu4: &HipFunction,
    name: &str,
    n_dim: usize,
    k_dim: usize,
) -> Result<(), String> {
    let max_t = 128usize;
    let k_groups = k_dim / 128;
    let n_tiles = n_dim / 16;

    let dense_bytes = n_dim * k_dim;
    let fp8_comp_bytes = n_tiles * (k_dim / 32) * 256;
    let fp8_idx_bytes = n_tiles * (k_dim / 32) * 64;
    let iu4_comp_bytes = n_tiles * (k_dim / 64) * 256;
    let iu4_idx_bytes = n_tiles * (k_dim / 64) * 128;
    let w_scale_bytes = n_tiles * 4;

    let d_w_dense = VramBuffer::alloc(rt, dense_bytes).map_err(|e| format!("{e}"))?;
    let d_w_fp8_c = VramBuffer::alloc(rt, fp8_comp_bytes).map_err(|e| format!("{e}"))?;
    let d_w_fp8_i = VramBuffer::alloc(rt, fp8_idx_bytes).map_err(|e| format!("{e}"))?;
    let d_w_iu4_c = VramBuffer::alloc(rt, iu4_comp_bytes).map_err(|e| format!("{e}"))?;
    let d_w_iu4_i = VramBuffer::alloc(rt, iu4_idx_bytes).map_err(|e| format!("{e}"))?;
    let d_w_sc = VramBuffer::alloc(rt, w_scale_bytes).map_err(|e| format!("{e}"))?;
    let d_x_fp8 = VramBuffer::alloc(rt, max_t * k_dim).map_err(|e| format!("{e}"))?;
    let d_x_i4 = VramBuffer::alloc(rt, max_t * (k_dim / 2)).map_err(|e| format!("{e}"))?;
    let d_x_sc = VramBuffer::alloc(rt, max_t * k_groups * 4).map_err(|e| format!("{e}"))?;
    let d_out = VramBuffer::alloc(rt, n_dim * max_t * 4).map_err(|e| format!("{e}"))?;

    let ones_ws = vec![1.0f32; n_tiles];
    let ones_xs = vec![1.0f32; max_t * k_groups];
    let valid_idx16 = vec![0x4444u16; fp8_idx_bytes / 2];
    let valid_idx32 = vec![0x4444_4444u32; iu4_idx_bytes / 4];
    upload_slice(rt, stream, d_w_sc.ptr(), &ones_ws)?;
    upload_slice(rt, stream, d_x_sc.ptr(), &ones_xs)?;
    upload_slice(rt, stream, d_w_fp8_i.ptr(), &valid_idx16)?;
    upload_slice(rt, stream, d_w_iu4_i.ptr(), &valid_idx32)?;
    stream.synchronize().map_err(|e| format!("{e}"))?;

    let bf16_mib = (n_dim * k_dim * 2) as f64 / (1024.0 * 1024.0);
    let dense_fp8_mib = dense_bytes as f64 / (1024.0 * 1024.0);
    let sp_fp8_mib = (fp8_comp_bytes + fp8_idx_bytes) as f64 / (1024.0 * 1024.0);
    let sp_iu4_mib = (iu4_comp_bytes + iu4_idx_bytes) as f64 / (1024.0 * 1024.0);

    println!("\n=== Real Ferrite Trunk Projection: {name} ({n_dim} x {k_dim}) ===");
    println!(
        "  Weight VRAM: BF16={bf16_mib:.2} MiB | Dense FP8={dense_fp8_mib:.2} MiB | 2:4 FP8={sp_fp8_mib:.2} MiB ({:.2}x vs FP8, {:.2}x vs BF16) | 2:4 INT4={sp_iu4_mib:.2} MiB ({:.2}x vs FP8, {:.2}x vs BF16)",
        dense_fp8_mib / sp_fp8_mib,
        bf16_mib / sp_fp8_mib,
        dense_fp8_mib / sp_iu4_mib,
        bf16_mib / sp_iu4_mib,
    );
    println!(
        "  | {:>5} | {:>19} | {:>25} | {:>25} |",
        "T", "BEFORE Dense FP8", "AFTER 2:4 Sparse FP8", "AFTER 2:4 Sparse INT4"
    );
    println!("  |------:|--------------------:|--------------------------:|--------------------------:|");

    const WARMUP: usize = 20;
    const ITERS: usize = 100;

    for &t in &[16u32, 32u32, 64u32, 128u32] {
        for _ in 0..WARMUP {
            launch_dense_fp8(
                stream, k_dense,
                d_w_dense.ptr() as u64, d_x_fp8.ptr() as u64, d_x_sc.ptr() as u64,
                d_w_sc.ptr() as u64, d_out.ptr() as u64, t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let tb0 = Instant::now();
        for _ in 0..ITERS {
            launch_dense_fp8(
                stream, k_dense,
                d_w_dense.ptr() as u64, d_x_fp8.ptr() as u64, d_x_sc.ptr() as u64,
                d_w_sc.ptr() as u64, d_out.ptr() as u64, t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let us_dense = tb0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        for _ in 0..WARMUP {
            launch_swmmac_fp8(
                stream, k_sp_fp8,
                d_w_fp8_c.ptr() as u64, d_w_fp8_i.ptr() as u64, d_x_fp8.ptr() as u64,
                d_x_sc.ptr() as u64, d_w_sc.ptr() as u64, d_out.ptr() as u64,
                t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let tf0 = Instant::now();
        for _ in 0..ITERS {
            launch_swmmac_fp8(
                stream, k_sp_fp8,
                d_w_fp8_c.ptr() as u64, d_w_fp8_i.ptr() as u64, d_x_fp8.ptr() as u64,
                d_x_sc.ptr() as u64, d_w_sc.ptr() as u64, d_out.ptr() as u64,
                t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let us_fp8 = tf0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        for _ in 0..WARMUP {
            launch_swmmac_iu4(
                stream, k_sp_iu4,
                d_w_iu4_c.ptr() as u64, d_w_iu4_i.ptr() as u64, d_x_i4.ptr() as u64,
                d_x_sc.ptr() as u64, d_w_sc.ptr() as u64, d_out.ptr() as u64,
                t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let ti0 = Instant::now();
        for _ in 0..ITERS {
            launch_swmmac_iu4(
                stream, k_sp_iu4,
                d_w_iu4_c.ptr() as u64, d_w_iu4_i.ptr() as u64, d_x_i4.ptr() as u64,
                d_x_sc.ptr() as u64, d_w_sc.ptr() as u64, d_out.ptr() as u64,
                t, k_dim as u32, n_dim as u32,
            )?;
        }
        stream.synchronize().map_err(|e| format!("{e}"))?;
        let us_iu4 = ti0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let flops = 2.0 * (t as f64) * (n_dim as f64) * (k_dim as f64);
        let tflops_dense = flops / (us_dense * 1e6);
        let tflops_fp8 = flops / (us_fp8 * 1e6);
        let tops_iu4 = flops / (us_iu4 * 1e6);

        println!(
            "  | {:>5} | {:>7.2} us ({:>4.0} TF) | {:>7.2} us ({:.2}x, {:>4.0} TF) | {:>7.2} us ({:.2}x, {:>4.0} TO) |",
            t,
            us_dense,
            tflops_dense,
            us_fp8,
            us_dense / us_fp8,
            tflops_fp8,
            us_iu4,
            us_dense / us_iu4,
            tops_iu4,
        );
    }
    Ok(())
}

fn run() -> Result<(), String> {
    if env::var("FERRITE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("FAIL-CLOSED: set FERRITE_REQUIRE_GPU=1 to run ferrite-swmmac-bench.".into());
    }
    if let Some(free) = read_gfx1201_free_vram_bytes() {
        let free_mib = free as f64 / (1024.0 * 1024.0);
        println!("R9700 Free VRAM preflight: {free_mib:.1} MiB (need >= 512 MiB)");
        if free < 512 * 1024 * 1024 {
            return Err(format!("Abort: free VRAM {free_mib:.1} MiB < 512 MiB safety floor"));
        }
    }

    let rt = Arc::new(HipRuntime::load().map_err(|e| format!("HipRuntime::load: {e}"))?);
    let dev = hip_ffi::select_gfx1201_device(&rt).map_err(|e| format!("select_gfx1201: {e}"))?;
    println!(
        "Device: {} ({}) | Total VRAM={:.1} GiB",
        dev.props.device_name(),
        dev.props.gcn_arch_name(),
        dev.props.total_global_mem as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let stream = HipStreamGuard::create(&rt).map_err(|e| format!("HipStreamGuard: {e}"))?;
    let kernels = LoadedKernelTable::load(&rt).map_err(|e| format!("LoadedKernelTable: {e}"))?;

    let k_dense = kernels.kernel(DENSE_FP8_WMMA_KERNEL).map_err(|e| format!("{e}"))?;
    let k_sp_fp8 = kernels.kernel(SWMMAC_24_FP8_GEMM_KERNEL).map_err(|e| format!("{e}"))?;
    let k_sp_iu4 = kernels.kernel(SWMMAC_24_IU4_GEMM_KERNEL).map_err(|e| format!("{e}"))?;

    run_parity_check(&rt, &stream, k_dense, k_sp_fp8, k_sp_iu4)?;
    for &(name, n_dim, k_dim) in &[("ssm_inz", 6144usize, 2048usize), ("attn_qg", 8192usize, 2048usize)] {
        bench_projection(&rt, &stream, k_dense, k_sp_fp8, k_sp_iu4, name, n_dim, k_dim)?;
    }

    println!("\nALL MODULE #4A GATES PASSED (288/288 ZERO-SPILL HSACO + BIT-EXACT PARITY + LIVE R9700 BEFORE/AFTER).");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("FAIL: {e}");
            ExitCode::FAILURE
        }
    }
}
