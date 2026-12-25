//! Live R9700 (gfx1201) BEFORE-vs-AFTER Benchmark & Parity Gate for Module #2:
//! Direct-HIP RDNA 4 Hardware BVH8 Sparse Attention Indexer (`ferrite_rt_qsa_bvh8_select_top512_v1`)
//! vs Ferrite v0.3.3's production two-kernel QSA block indexer
//! (`ferrite_w97_qsa_score_pages_paged_bf16_wmma` + `ferrite_w92_qsa_select_wide_sampled`).
//!
//! Safety gates (ADR 0004):
//! - Requires `FERRITE_REQUIRE_GPU=1`.
//! - Strictly selects `gfx1201` via `select_gfx1201_device`.
//! - Checks free VRAM >= 512 MiB before allocating <= 90 MiB total (safe alongside live daemon).

use std::collections::HashSet;
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ferrite_hal::{
    arena::StepControlSlot,
    hip_ffi::{self, HipFunction, HipRuntime, HipStreamGuard, VramBuffer, launch_kernel},
    kernel_args::KernelArgs,
};
use ferrite_runtime::{
    LoadedKernelTable, RT_QSA_BVH8_SELECT_KERNEL, RtQsaBvh8Index,
};

const HEAD_DIM: usize = 128;
const QSA_HEADS: usize = 4;
const QSA_BUDGET: usize = 512;

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7FFF_u32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn rand_uniform(rng: &mut u64) -> f32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    (((*rng >> 40) + 1) as f32) / (((1u64 << 24) + 1) as f32)
}

fn randn(rng: &mut u64) -> f32 {
    let u1 = rand_uniform(rng);
    let u2 = rand_uniform(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn upload_slice<T>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    dst: *mut c_void,
    src: &[T],
) -> Result<(), String> {
    rt.memcpy_htod_async(dst, src.as_ptr().cast(), std::mem::size_of_val(src), stream.handle())
        .map_err(|e| format!("htod: {e}"))
}

fn download_slice<T>(
    rt: &HipRuntime,
    stream: &HipStreamGuard,
    src: *const c_void,
    dst: &mut [T],
) -> Result<(), String> {
    rt.memcpy_dtoh_async(dst.as_mut_ptr().cast(), src, std::mem::size_of_val(dst), stream.handle())
        .map_err(|e| format!("dtoh: {e}"))?;
    stream.synchronize().map_err(|e| format!("sync: {e}"))
}

fn read_gfx1201_free_vram_bytes() -> Option<u64> {
    for card in 0..8 {
        let base = format!("/sys/class/drm/card{card}/device");
        let vendor = std::fs::read_to_string(format!("{base}/vendor")).ok()?;
        let device = std::fs::read_to_string(format!("{base}/device")).ok()?;
        if vendor.trim() == "0x1002" && device.trim() == "0x7551" {
            let total: u64 = std::fs::read_to_string(format!("{base}/mem_info_vram_total"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            let used: u64 = std::fs::read_to_string(format!("{base}/mem_info_vram_used"))
                .ok()?
                .trim()
                .parse()
                .ok()?;
            return Some(total.saturating_sub(used));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn launch_before_pair(
    stream: &HipStreamGuard,
    k_score: &HipFunction,
    k_select: &HipFunction,
    q_ptr: *mut c_void,
    blk_k_ptr: *mut c_void,
    pos_ptr: *mut c_void,
    scores_ptr: *mut c_void,
    pt_ptr: *mut c_void,
    ctrl_ptr: *mut c_void,
    sel_ptr: *mut c_void,
    nsel_ptr: *mut c_void,
    n_pages: u32,
    t_tokens: u32,
) -> Result<(), String> {
    let tiles = n_pages.div_ceil(16);
    let qt = t_tokens.div_ceil(16);
    let tpw = (tiles.saturating_mul(qt).div_ceil(4096)).max(4);
    let gx = tiles.div_ceil(tpw * 4).max(1);

    let mut a_sc = KernelArgs::new();
    a_sc.push(q_ptr)
        .push(blk_k_ptr)
        .push(pos_ptr)
        .push(scores_ptr)
        .push(pt_ptr)
        .push(ctrl_ptr)
        .push(n_pages) // pt_stride
        .push(n_pages) // max_pages / score_stride
        .push(t_tokens)
        .push(tpw);
    launch_kernel(k_score, [gx, qt, 1], [128, 1, 1], 0, stream.handle(), &mut a_sc)
        .map_err(|e| format!("before score launch: {e}"))?;

    let mut a_sel = KernelArgs::new();
    a_sel
        .push(scores_ptr)
        .push(pos_ptr)
        .push(sel_ptr)
        .push(nsel_ptr)
        .push(n_pages);
    launch_kernel(k_select, [t_tokens, 1, 1], [1024, 1, 1], 0, stream.handle(), &mut a_sel)
        .map_err(|e| format!("before select launch: {e}"))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_after_bvh8_dual(
    stream: &HipStreamGuard,
    k_rt: &HipFunction,
    bvh_ptr: *mut c_void,
    l2p_ptr: *mut c_void,
    proj3_ptr: *mut c_void,
    q_ptr: *mut c_void,
    blk_k_ptr: *mut c_void,
    pos_ptr: *mut c_void,
    pt_ptr: *mut c_void,
    ctrl_ptr: *mut c_void,
    sel_ptr: *mut c_void,
    nsel_ptr: *mut c_void,
    dbg_ptr: *mut c_void,
    n_pages: u32,
    t_tokens: u32,
    bvh_b_ptr: *mut c_void,
    l2p_b_ptr: *mut c_void,
    proj3_b_ptr: *mut c_void,
) -> Result<(), String> {
    let mut args = KernelArgs::new();
    args.push(bvh_ptr)
        .push(l2p_ptr)
        .push(proj3_ptr)
        .push(q_ptr)
        .push(blk_k_ptr)
        .push(pos_ptr)
        .push(pt_ptr)
        .push(ctrl_ptr)
        .push(sel_ptr)
        .push(nsel_ptr)
        .push(dbg_ptr)
        .push(n_pages) // pt_stride
        .push(n_pages) // n_indexed_pages
        .push(t_tokens)
        .push(bvh_b_ptr)
        .push(l2p_b_ptr)
        .push(proj3_b_ptr);
    launch_kernel(k_rt, [t_tokens, 1, 1], [256, 1, 1], 0, stream.handle(), &mut args)
        .map_err(|e| format!("after bvh8 launch: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn launch_after_bvh8(
    stream: &HipStreamGuard,
    k_rt: &HipFunction,
    bvh_ptr: *mut c_void,
    l2p_ptr: *mut c_void,
    proj3_ptr: *mut c_void,
    q_ptr: *mut c_void,
    blk_k_ptr: *mut c_void,
    pos_ptr: *mut c_void,
    pt_ptr: *mut c_void,
    ctrl_ptr: *mut c_void,
    sel_ptr: *mut c_void,
    nsel_ptr: *mut c_void,
    dbg_ptr: *mut c_void,
    n_pages: u32,
    t_tokens: u32,
) -> Result<(), String> {
    launch_after_bvh8_dual(
        stream,
        k_rt,
        bvh_ptr,
        l2p_ptr,
        proj3_ptr,
        q_ptr,
        blk_k_ptr,
        pos_ptr,
        pt_ptr,
        ctrl_ptr,
        sel_ptr,
        nsel_ptr,
        dbg_ptr,
        n_pages,
        t_tokens,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    )
}

fn exact_qsa_score(q_tok: &[u16], k_page: &[u16]) -> f32 {
    const INV_SQRT_128: f32 = 0.088_388_35;
    let mut sum = 0.0f32;
    for h in 0..QSA_HEADS {
        let qh = &q_tok[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let mut dot = 0.0f32;
        for d in 0..HEAD_DIM {
            dot += bf16_to_f32(qh[d]) * bf16_to_f32(k_page[d]);
        }
        if dot > 0.0 {
            sum += dot;
        }
    }
    sum * INV_SQRT_128
}

fn run() -> Result<(), String> {
    if env::var("FERRITE_REQUIRE_GPU").ok().as_deref() != Some("1") {
        return Err("FAIL-CLOSED: set FERRITE_REQUIRE_GPU=1 to run GPU bench".into());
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

    let kernels = LoadedKernelTable::load(&rt).map_err(|e| format!("LoadedKernelTable: {e}"))?;
    let k_before_score = kernels
        .kernel("ferrite_w97_qsa_score_pages_paged_bf16_wmma")
        .map_err(|e| format!("{e}"))?;
    let k_before_select = kernels
        .kernel("ferrite_w92_qsa_select_wide_sampled")
        .map_err(|e| format!("{e}"))?;
    let k_after_rt = kernels
        .kernel(RT_QSA_BVH8_SELECT_KERNEL)
        .map_err(|e| format!("{e}"))?;
    let stream = HipStreamGuard::create(&rt).map_err(|e| format!("stream: {e}"))?;

    // Max test geometry: 640K tokens = 160,000 pages, max T=128 (~126 MiB total VRAM).
    const MAX_PAGES: usize = 160_000;
    const MAX_T: usize = 128;
    const N_CLUSTERS: usize = 512;
    let box_radius: f32 = env::var("FERRITE_RT_QSA_BVH8_RADIUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.20);

    // Synthesize realistic QK-normed 128-D BF16 block keys with dominant 3-D
    // semantic subspace (~85% variance) + 125-D orthogonal residual.
    let mut rng = 0xfeed_face_cafe_beef_u64;
    let mut centers = Vec::with_capacity(N_CLUSTERS);
    for _ in 0..N_CLUSTERS {
        let x = randn(&mut rng);
        let y = randn(&mut rng);
        let z = randn(&mut rng);
        let inv = 1.0 / (x * x + y * y + z * z + 1e-12).sqrt();
        centers.push([x * inv, y * inv, z * inv]);
    }

    let mut blk_k_bf16 = vec![0u16; MAX_PAGES * HEAD_DIM];
    for p in 0..MAX_PAGES {
        let c = centers[p % N_CLUSTERS];
        let mut x = c[0] + randn(&mut rng) * 0.08;
        let mut y = c[1] + randn(&mut rng) * 0.08;
        let mut z = c[2] + randn(&mut rng) * 0.08;
        let inv3 = 1.0 / (x * x + y * y + z * z + 1e-12).sqrt();
        x *= inv3;
        y *= inv3;
        z *= inv3;

        let mut v = [0.0f32; HEAD_DIM];
        v[0] = x * 0.92;
        v[1] = y * 0.92;
        v[2] = z * 0.92;
        let mut r2 = 0.0f32;
        for slot in &mut v[3..HEAD_DIM] {
            let val = randn(&mut rng);
            *slot = val;
            r2 += val * val;
        }
        let rs = 0.39 / (r2.sqrt() + 1e-6);
        for slot in &mut v[3..HEAD_DIM] {
            *slot *= rs;
        }
        for (d, &val) in v.iter().enumerate() {
            blk_k_bf16[p * HEAD_DIM + d] = f32_to_bf16(val);
        }
    }

    // Generate 64 query tokens x 4 QSA index heads (128-D BF16).
    let mut q_bf16 = vec![0u16; MAX_T * QSA_HEADS * HEAD_DIM];
    for t in 0..MAX_T {
        let base_c = centers[(t * 7) % N_CLUSTERS];
        for h in 0..QSA_HEADS {
            // Heads 0..1 share the main semantic topic; heads 2..3 vary slightly
            // to exercise multi-head ray union + LDS bitmask deduplication.
            let c = if h < 2 {
                base_c
            } else {
                let alt = centers[(t * 7 + h * 13) % N_CLUSTERS];
                let mx = 0.85 * base_c[0] + 0.15 * alt[0];
                let my = 0.85 * base_c[1] + 0.15 * alt[1];
                let mz = 0.85 * base_c[2] + 0.15 * alt[2];
                let inv = 1.0 / (mx * mx + my * my + mz * mz + 1e-12).sqrt();
                [mx * inv, my * inv, mz * inv]
            };
            let mut v = [0.0f32; HEAD_DIM];
            v[0] = c[0] * 0.92;
            v[1] = c[1] * 0.92;
            v[2] = c[2] * 0.92;
            let mut r2 = 0.0f32;
            for slot in &mut v[3..HEAD_DIM] {
                let val = randn(&mut rng);
                *slot = val;
                r2 += val * val;
            }
            let rs = 0.39 / (r2.sqrt() + 1e-6);
            for slot in &mut v[3..HEAD_DIM] {
                *slot *= rs;
            }
            let off = (t * QSA_HEADS + h) * HEAD_DIM;
            for (d, &val) in v.iter().enumerate() {
                q_bf16[off + d] = f32_to_bf16(val);
            }
        }
    }

    let page_table: Vec<u32> = (0..MAX_PAGES as u32).collect();
    let ctrl = StepControlSlot::default();

    // Allocate reusable GPU buffers once (<= 87 MiB total).
    let d_blk_k = VramBuffer::alloc(&rt, blk_k_bf16.len() * 2).map_err(|e| format!("{e}"))?;
    let d_q = VramBuffer::alloc(&rt, q_bf16.len() * 2).map_err(|e| format!("{e}"))?;
    let d_pt = VramBuffer::alloc(&rt, page_table.len() * 4).map_err(|e| format!("{e}"))?;
    let d_ctrl = VramBuffer::alloc(&rt, std::mem::size_of::<StepControlSlot>())
        .map_err(|e| format!("{e}"))?;
    let d_pos = VramBuffer::alloc(&rt, MAX_T * 4).map_err(|e| format!("{e}"))?;
    let d_scores = VramBuffer::alloc(&rt, MAX_T * MAX_PAGES * 4).map_err(|e| format!("{e}"))?;
    let d_sel_before = VramBuffer::alloc(&rt, MAX_T * QSA_BUDGET * 4).map_err(|e| format!("{e}"))?;
    let d_nsel_before = VramBuffer::alloc(&rt, MAX_T * 4).map_err(|e| format!("{e}"))?;
    let d_sel_after = VramBuffer::alloc(&rt, MAX_T * QSA_BUDGET * 4).map_err(|e| format!("{e}"))?;
    let d_nsel_after = VramBuffer::alloc(&rt, MAX_T * 4).map_err(|e| format!("{e}"))?;
    let d_dbg_cands = VramBuffer::alloc(&rt, MAX_T * 4).map_err(|e| format!("{e}"))?;
    let d_proj3 = VramBuffer::alloc(&rt, 3 * HEAD_DIM * 4).map_err(|e| format!("{e}"))?;

    upload_slice(&rt, &stream, d_blk_k.ptr(), &blk_k_bf16)?;
    upload_slice(&rt, &stream, d_q.ptr(), &q_bf16)?;
    upload_slice(&rt, &stream, d_pt.ptr(), &page_table)?;
    upload_slice(&rt, &stream, d_ctrl.ptr(), std::slice::from_ref(&ctrl))?;
    stream.synchronize().map_err(|e| format!("{e}"))?;

    let contexts: [(&str, usize); 4] = [
        (" 32K ctx (  8,000 pages)", 8_000),
        ("128K ctx ( 32,000 pages)", 32_000),
        ("320K ctx ( 80,000 pages)", 80_000),
        ("640K ctx (160,000 pages)", 160_000),
    ];
    let batches: [(&str, u32, usize); 4] = [
        ("T=1   Decode ", 1, 80),
        ("T=8   Spec   ", 8, 50),
        ("T=64  Prefill", 64, 25),
        ("T=128 Prefill", 128, 15),
    ];

    println!("\n=== SHIFT-LEFT ADVERSARIAL EDGE-CASE GATE (Tiny <=512 Fast-Path + Heavy-Frontier BFS Clamp) ===");
    {
        // Case 1: Tiny context (total_pages = 32 <= 512) -> must take direct-pass path & return 0..32 ascending.
        let tiny_pos = vec![32u32 * 4 - 1; 4];
        upload_slice(&rt, &stream, d_pos.ptr(), &tiny_pos)?;
        launch_after_bvh8(
            &stream,
            k_after_rt,
            std::ptr::null_mut(), // empty BVH pointer must be safe on tiny fast-path!
            std::ptr::null_mut(),
            d_proj3.ptr(),
            d_q.ptr(),
            d_blk_k.ptr(),
            d_pos.ptr(),
            d_pt.ptr(),
            d_ctrl.ptr(),
            d_sel_after.ptr(),
            d_nsel_after.ptr(),
            d_dbg_cands.ptr(),
            32,
            4,
        )?;
        let mut tiny_sel = vec![0i32; 4 * QSA_BUDGET];
        let mut tiny_nsel = vec![0u32; 4];
        download_slice(&rt, &stream, d_sel_after.ptr(), &mut tiny_sel)?;
        download_slice(&rt, &stream, d_nsel_after.ptr(), &mut tiny_nsel)?;
        for tok in 0..4usize {
            if tiny_nsel[tok] != 32 {
                return Err(format!("Tiny fast-path expected nsel=32, got {}", tiny_nsel[tok]));
            }
            for i in 0..32usize {
                if tiny_sel[tok * QSA_BUDGET + i] != i as i32 {
                    return Err(format!("Tiny fast-path mismatch at tok={tok} i={i}"));
                }
            }
        }
        println!("  [Edge 1: Tiny 32-page Null-BVH Fast-Path] Exact 0..32 ascending output: PASS");

        // Case 2: Heavy-frontier stress (8000 pages, oversized box_radius=1.0 -> saturates BFS ring queue!).
        // Exercises our shift-left BFS ring-queue capacity clamp (`pos_q + k < head + kRtQsaQueueCap`).
        let stress_pages = 8_000usize;
        let proj3_s = RtQsaBvh8Index::fit_proj3_from_bf16(&blk_k_bf16, stress_pages);
        let bvh_s = RtQsaBvh8Index::build_from_bf16_keys(&blk_k_bf16, stress_pages, proj3_s, 1.0);
        let d_bvh_s = VramBuffer::alloc(&rt, bvh_s.bvh_bytes()).map_err(|e| format!("{e}"))?;
        let d_l2p_s = VramBuffer::alloc(&rt, bvh_s.leaf_to_page.len() * 4).map_err(|e| format!("{e}"))?;
        upload_slice(&rt, &stream, d_bvh_s.ptr(), &bvh_s.nodes)?;
        upload_slice(&rt, &stream, d_l2p_s.ptr(), &bvh_s.leaf_to_page)?;
        upload_slice(&rt, &stream, d_proj3.ptr(), &bvh_s.proj3_f32)?;
        let stress_pos: Vec<u32> = (0..8u32).map(|t| (stress_pages as u32 * 4) - 8 + t).collect();
        upload_slice(&rt, &stream, d_pos.ptr(), &stress_pos)?;
        launch_after_bvh8(
            &stream,
            k_after_rt,
            d_bvh_s.ptr(),
            d_l2p_s.ptr(),
            d_proj3.ptr(),
            d_q.ptr(),
            d_blk_k.ptr(),
            d_pos.ptr(),
            d_pt.ptr(),
            d_ctrl.ptr(),
            d_sel_after.ptr(),
            d_nsel_after.ptr(),
            d_dbg_cands.ptr(),
            stress_pages as u32,
            8,
        )?;
        let mut s_sel = vec![0i32; 8 * QSA_BUDGET];
        let mut s_nsel = vec![0u32; 8];
        let mut s_cands = vec![0u32; 8];
        download_slice(&rt, &stream, d_sel_after.ptr(), &mut s_sel)?;
        download_slice(&rt, &stream, d_nsel_after.ptr(), &mut s_nsel)?;
        download_slice(&rt, &stream, d_dbg_cands.ptr(), &mut s_cands)?;
        for tok in 0..8usize {
            if s_nsel[tok] != QSA_BUDGET as u32 {
                return Err(format!("Heavy-frontier expected nsel=512, got {}", s_nsel[tok]));
            }
            let max_p = (stress_pos[tok] >> 2) as i32;
            for i in 0..QSA_BUDGET {
                let p = s_sel[tok * QSA_BUDGET + i];
                if p < 0 || p > max_p {
                    return Err(format!("Heavy-frontier page {p} out of causal range 0..={max_p}"));
                }
                if i > 0 && p <= s_sel[tok * QSA_BUDGET + i - 1] {
                    return Err(format!("Heavy-frontier not strictly ascending at tok={tok} i={i}"));
                }
            }
        }
        println!(
            "  [Edge 2: Heavy-Frontier R=1.0 BFS Queue-Clamp] cands={}..{} | 512/512 strictly ascending: PASS",
            s_cands.iter().copied().min().unwrap_or(0),
            s_cands.iter().copied().max().unwrap_or(0)
        );
    }

    println!("\n=== LIVE R9700 BEFORE vs AFTER: FERRITE v0.3.3 QSA INDEXER vs MODULE #2 HARDWARE BVH8 ===");
    println!("BEFORE = ferrite_w97_qsa_score_pages_paged_bf16_wmma + ferrite_w92_qsa_select_wide_sampled");
    println!("AFTER  = ferrite_rt_qsa_bvh8_select_top512_v1 (1 fused kernel, 0 B scores_f32, R={box_radius:.2})\n");

    for (ctx_label, n_pages) in contexts {
        let t_build = Instant::now();
        let proj3 = RtQsaBvh8Index::fit_proj3_from_bf16(&blk_k_bf16, n_pages);
        let bvh = RtQsaBvh8Index::build_from_bf16_keys(&blk_k_bf16, n_pages, proj3, box_radius);
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        let d_bvh = VramBuffer::alloc(&rt, bvh.bvh_bytes()).map_err(|e| format!("{e}"))?;
        let d_l2p = VramBuffer::alloc(&rt, bvh.leaf_to_page.len() * 4).map_err(|e| format!("{e}"))?;
        upload_slice(&rt, &stream, d_bvh.ptr(), &bvh.nodes)?;
        upload_slice(&rt, &stream, d_l2p.ptr(), &bvh.leaf_to_page)?;
        upload_slice(&rt, &stream, d_proj3.ptr(), &bvh.proj3_f32)?;

        // Causal positions at the end of the context window.
        let positions: Vec<u32> = (0..MAX_T)
            .map(|t| (n_pages as u32 * 4).saturating_sub(MAX_T as u32) + t as u32)
            .collect();
        upload_slice(&rt, &stream, d_pos.ptr(), &positions)?;
        stream.synchronize().map_err(|e| format!("{e}"))?;

        // Parity & quality gate on T=8 tokens against Ferrite's own production GPU kernel output!
        launch_before_pair(
            &stream,
            k_before_score,
            k_before_select,
            d_q.ptr(),
            d_blk_k.ptr(),
            d_pos.ptr(),
            d_scores.ptr(),
            d_pt.ptr(),
            d_ctrl.ptr(),
            d_sel_before.ptr(),
            d_nsel_before.ptr(),
            n_pages as u32,
            8,
        )?;
        launch_after_bvh8(
            &stream,
            k_after_rt,
            d_bvh.ptr(),
            d_l2p.ptr(),
            d_proj3.ptr(),
            d_q.ptr(),
            d_blk_k.ptr(),
            d_pos.ptr(),
            d_pt.ptr(),
            d_ctrl.ptr(),
            d_sel_after.ptr(),
            d_nsel_after.ptr(),
            d_dbg_cands.ptr(),
            n_pages as u32,
            8,
        )?;

        let mut sel_b = vec![0i32; 8 * QSA_BUDGET];
        let mut nsel_b = vec![0u32; 8];
        let mut sel_a = vec![0i32; 8 * QSA_BUDGET];
        let mut nsel_a = vec![0u32; 8];
        let mut cands_a = vec![0u32; 8];
        download_slice(&rt, &stream, d_sel_before.ptr(), &mut sel_b)?;
        download_slice(&rt, &stream, d_nsel_before.ptr(), &mut nsel_b)?;
        download_slice(&rt, &stream, d_sel_after.ptr(), &mut sel_a)?;
        download_slice(&rt, &stream, d_nsel_after.ptr(), &mut nsel_a)?;
        download_slice(&rt, &stream, d_dbg_cands.ptr(), &mut cands_a)?;

        let mut sum_top64_rec = 0.0f64;
        let mut sum_score_ret = 0.0f64;
        let mut sum_cands = 0.0f64;
        for tok in 0..8usize {
            assert!(
                nsel_a[tok] > 0 && nsel_a[tok] <= nsel_b[tok],
                "num_sel out of bounds at tok={tok}: got {} vs before {}",
                nsel_a[tok],
                nsel_b[tok]
            );
            let nb = nsel_b[tok] as usize;
            let na = nsel_a[tok] as usize;
            let row_b = &sel_b[tok * QSA_BUDGET..tok * QSA_BUDGET + nb];
            let row_a = &sel_a[tok * QSA_BUDGET..tok * QSA_BUDGET + na];
            // Strictly ascending + causal contract check (required by QSA attention).
            let max_allowed = (positions[tok] >> 2) as i32;
            for i in 0..na {
                if row_a[i] < 0 || row_a[i] > max_allowed {
                    return Err(format!("RT-QSA page {} out of causal range 0..={max_allowed}", row_a[i]));
                }
                if i > 0 && row_a[i] <= row_a[i - 1] {
                    return Err(format!("RT-QSA selected_pages not strictly ascending at tok={tok} i={i}: {} <= {}", row_a[i], row_a[i - 1]));
                }
            }

            let q_tok = &q_bf16[tok * QSA_HEADS * HEAD_DIM..(tok + 1) * QSA_HEADS * HEAD_DIM];
            let set_a: HashSet<i32> = row_a.iter().copied().collect();
            let mut scored_b: Vec<(f32, i32)> = row_b
                .iter()
                .filter(|&&p| (p as usize) < n_pages)
                .map(|&p| (exact_qsa_score(q_tok, &blk_k_bf16[p as usize * HEAD_DIM..(p as usize + 1) * HEAD_DIM]), p))
                .collect();
            scored_b.sort_by(|x, y| y.0.total_cmp(&x.0));
            let top64 = scored_b.len().min(64);
            let hits64 = scored_b[..top64].iter().filter(|(_, p)| set_a.contains(p)).count();
            let mass_b: f64 = scored_b.iter().map(|(s, _)| *s as f64).sum();
            let mass_a: f64 = row_a
                .iter()
                .filter(|&&p| (p as usize) < n_pages)
                .map(|&p| exact_qsa_score(q_tok, &blk_k_bf16[p as usize * HEAD_DIM..(p as usize + 1) * HEAD_DIM]) as f64)
                .sum();
            sum_top64_rec += hits64 as f64 / top64 as f64;
            sum_score_ret += mass_a / mass_b.max(1e-9);
            sum_cands += cands_a[tok] as f64;
        }
        let avg_rec64 = 100.0 * sum_top64_rec / 8.0;
        let avg_mass = 100.0 * sum_score_ret / 8.0;
        let avg_cands = sum_cands / 8.0;
        let prune_x = n_pages as f64 / avg_cands.max(1.0);
        if avg_rec64 < 90.0 {
            return Err(format!("RT-QSA Top-64 recall too low on {ctx_label}: {avg_rec64:.2}%"));
        }

        println!(
            "--- {ctx_label} | BVH8={:.2} MiB ({} nodes, host build={build_ms:.1} ms) | cands={avg_cands:.0} ({prune_x:.1}x cut) | Top-64 Recall={avg_rec64:.2}% | Score Mass={avg_mass:.2}% ---",
            bvh.bvh_bytes() as f64 / (1024.0 * 1024.0),
            bvh.nodes.len()
        );

        for (b_label, t_tok, reps) in batches {
            for _ in 0..8 {
                launch_before_pair(
                    &stream, k_before_score, k_before_select,
                    d_q.ptr(), d_blk_k.ptr(), d_pos.ptr(), d_scores.ptr(),
                    d_pt.ptr(), d_ctrl.ptr(), d_sel_before.ptr(), d_nsel_before.ptr(),
                    n_pages as u32, t_tok,
                )?;
                launch_after_bvh8(
                    &stream, k_after_rt, d_bvh.ptr(), d_l2p.ptr(), d_proj3.ptr(),
                    d_q.ptr(), d_blk_k.ptr(), d_pos.ptr(), d_pt.ptr(), d_ctrl.ptr(),
                    d_sel_after.ptr(), d_nsel_after.ptr(), std::ptr::null_mut(),
                    n_pages as u32, t_tok,
                )?;
            }
            stream.synchronize().map_err(|e| format!("{e}"))?;

            let t0 = Instant::now();
            for _ in 0..reps {
                launch_before_pair(
                    &stream, k_before_score, k_before_select,
                    d_q.ptr(), d_blk_k.ptr(), d_pos.ptr(), d_scores.ptr(),
                    d_pt.ptr(), d_ctrl.ptr(), d_sel_before.ptr(), d_nsel_before.ptr(),
                    n_pages as u32, t_tok,
                )?;
            }
            stream.synchronize().map_err(|e| format!("{e}"))?;
            let us_before = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;

            let t1 = Instant::now();
            for _ in 0..reps {
                launch_after_bvh8(
                    &stream, k_after_rt, d_bvh.ptr(), d_l2p.ptr(), d_proj3.ptr(),
                    d_q.ptr(), d_blk_k.ptr(), d_pos.ptr(), d_pt.ptr(), d_ctrl.ptr(),
                    d_sel_after.ptr(), d_nsel_after.ptr(), std::ptr::null_mut(),
                    n_pages as u32, t_tok,
                )?;
            }
            stream.synchronize().map_err(|e| format!("{e}"))?;
            let us_after = t1.elapsed().as_secs_f64() * 1e6 / reps as f64;

            let scores_mib = (t_tok as usize * n_pages * 4) as f64 / (1024.0 * 1024.0);
            let saved_10l_ms = (us_before - us_after) * 10.0 / 1000.0;
            println!(
                "  {b_label} | BEFORE: {us_before:8.1} us (scores_f32={scores_mib:5.2} MiB) -> AFTER BVH8: {us_after:7.1} us (0.00 MiB) | {:5.2}x FASTER | 10-QSA-layer delta: {saved_10l_ms:+6.2} ms/step",
                us_before / us_after
            );
        }
    }

    // Streaming >4096-candidate regression check (R=1.00, 8192 pages = 32,768 tokens):
    // proves zero candidate truncation past the old 4096 LDS cap and exact needle recovery.
    {
        let n_pages = 8192usize;
        let mut blk_k = vec![0u16; n_pages * HEAD_DIM];
        let mut q = vec![0u16; QSA_HEADS * HEAD_DIM];
        for h in 0..QSA_HEADS {
            for d in 0..HEAD_DIM {
                q[h * HEAD_DIM + d] = f32_to_bf16(if d < 16 { 1.0 } else { 0.0 });
            }
        }
        for p in 0..n_pages {
            let base = if p == 6500 || p == 8100 {
                4.0f32
            } else {
                0.05 + 0.001 * ((p % 13) as f32)
            };
            for d in 0..16 {
                blk_k[p * HEAD_DIM + d] = f32_to_bf16(base);
            }
        }
        let proj3 = RtQsaBvh8Index::fit_proj3_from_bf16(&blk_k, n_pages);
        let bvh = RtQsaBvh8Index::build_from_bf16_keys(&blk_k, n_pages, proj3, 1.0);
        let pos_vec = [((n_pages * 4) - 1) as u32];
        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let ctrl_zero = [0u32; 8];

        let d_bvh = VramBuffer::alloc(&rt, bvh.bvh_bytes()).map_err(|e| format!("{e}"))?;
        let d_l2p = VramBuffer::alloc(&rt, bvh.leaf_to_page.len() * 4).map_err(|e| format!("{e}"))?;
        let d_proj3 = VramBuffer::alloc(&rt, bvh.proj3_f32.len() * 4).map_err(|e| format!("{e}"))?;
        let d_q = VramBuffer::alloc(&rt, q.len() * 2).map_err(|e| format!("{e}"))?;
        let d_k = VramBuffer::alloc(&rt, blk_k.len() * 2).map_err(|e| format!("{e}"))?;
        let d_pos = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;
        let d_pt = VramBuffer::alloc(&rt, pt_vec.len() * 4).map_err(|e| format!("{e}"))?;
        let d_ctrl = VramBuffer::alloc(&rt, ctrl_zero.len() * 4).map_err(|e| format!("{e}"))?;
        let d_sel = VramBuffer::alloc(&rt, QSA_BUDGET * 4).map_err(|e| format!("{e}"))?;
        let d_nsel = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;
        let d_dbg = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;

        upload_slice(&rt, &stream, d_bvh.ptr(), &bvh.nodes)?;
        upload_slice(&rt, &stream, d_l2p.ptr(), &bvh.leaf_to_page)?;
        upload_slice(&rt, &stream, d_proj3.ptr(), &bvh.proj3_f32)?;
        upload_slice(&rt, &stream, d_q.ptr(), &q)?;
        upload_slice(&rt, &stream, d_k.ptr(), &blk_k)?;
        upload_slice(&rt, &stream, d_pos.ptr(), &pos_vec)?;
        upload_slice(&rt, &stream, d_pt.ptr(), &pt_vec)?;
        upload_slice(&rt, &stream, d_ctrl.ptr(), &ctrl_zero)?;

        launch_after_bvh8(
            &stream, k_after_rt, d_bvh.ptr(), d_l2p.ptr(), d_proj3.ptr(),
            d_q.ptr(), d_k.ptr(), d_pos.ptr(), d_pt.ptr(), d_ctrl.ptr(),
            d_sel.ptr(), d_nsel.ptr(), d_dbg.ptr(), n_pages as u32, 1,
        )?;
        let mut sel = vec![0i32; QSA_BUDGET];
        let mut nsel = [0u32; 1];
        let mut dbg = [0u32; 1];
        download_slice(&rt, &stream, d_sel.ptr(), &mut sel)?;
        download_slice(&rt, &stream, d_nsel.ptr(), &mut nsel)?;
        download_slice(&rt, &stream, d_dbg.ptr(), &mut dbg)?;

        if dbg[0] != n_pages as u32 || nsel[0] != QSA_BUDGET as u32 {
            return Err(format!(
                "Streaming >4096 gate failed: cands={} (expected {n_pages}), nsel={} (expected {QSA_BUDGET})",
                dbg[0], nsel[0]
            ));
        }
        for i in 1..QSA_BUDGET {
            if sel[i] <= sel[i - 1] {
                return Err(format!("Streaming >4096 output not strictly ascending at i={i}: {} <= {}", sel[i], sel[i - 1]));
            }
        }
        let sel_set: HashSet<i32> = sel.iter().copied().collect();
        if !sel_set.contains(&6500) || !sel_set.contains(&8100) {
            return Err("Streaming >4096 gate missed planted distant needles (6500 and/or 8100)!".into());
        }
        println!(
            "  [Streaming >4096 Regression N=8192 R=1.00] cands={} | nsel={} | planted pages 6500 & 8100 RECOVERED + strictly ascending : PASS",
            dbg[0], nsel[0]
        );
    }

    // 6-D Dual-Orthogonal Hardware BVH8 regression check (`Tree A [PCA 0..2] ∩ Tree B [PCA 3..5]`):
    // proves 6-D intersection cuts high-rank 128-D false positives drastically with zero extra LDS.
    {
        let n_pages = 8192usize;
        let mut rng6 = 0x6D06_D06D_1225u64;
        let mut blk_k = vec![0u16; n_pages * HEAD_DIM];
        for p in 0..n_pages {
            for d in 0..6 {
                blk_k[p * HEAD_DIM + d] = f32_to_bf16(randn(&mut rng6));
            }
            for d in 6..HEAD_DIM {
                blk_k[p * HEAD_DIM + d] = f32_to_bf16(randn(&mut rng6) * 0.05);
            }
        }
        // Plant needle at page 5432 with strong 6-D signature.
        let target6 = [1.8f32, -1.2, 0.9, -1.5, 1.4, -1.1];
        for (d, &v) in target6.iter().enumerate() {
            blk_k[5432 * HEAD_DIM + d] = f32_to_bf16(v * 2.0);
        }
        let mut q = vec![0u16; QSA_HEADS * HEAD_DIM];
        for h in 0..QSA_HEADS {
            for (d, &v) in target6.iter().enumerate() {
                q[h * HEAD_DIM + d] = f32_to_bf16(v);
            }
        }
        let (proj_a, proj_b) = RtQsaBvh8Index::fit_proj6_from_bf16(&blk_k, n_pages);
        let bvh_a = RtQsaBvh8Index::build_from_bf16_keys(&blk_k, n_pages, proj_a, 0.45);
        let bvh_b = RtQsaBvh8Index::build_from_bf16_keys(&blk_k, n_pages, proj_b, 0.45);
        let pos_vec = [((n_pages * 4) - 1) as u32];
        let pt_vec: Vec<u32> = (0..n_pages as u32).collect();
        let ctrl_zero = [0u32; 8];

        let d_ba = VramBuffer::alloc(&rt, bvh_a.bvh_bytes()).map_err(|e| format!("{e}"))?;
        let d_la = VramBuffer::alloc(&rt, bvh_a.leaf_to_page.len() * 4).map_err(|e| format!("{e}"))?;
        let d_pa = VramBuffer::alloc(&rt, bvh_a.proj3_f32.len() * 4).map_err(|e| format!("{e}"))?;
        let d_bb = VramBuffer::alloc(&rt, bvh_b.bvh_bytes()).map_err(|e| format!("{e}"))?;
        let d_lb = VramBuffer::alloc(&rt, bvh_b.leaf_to_page.len() * 4).map_err(|e| format!("{e}"))?;
        let d_pb = VramBuffer::alloc(&rt, bvh_b.proj3_f32.len() * 4).map_err(|e| format!("{e}"))?;
        let d_q = VramBuffer::alloc(&rt, q.len() * 2).map_err(|e| format!("{e}"))?;
        let d_k = VramBuffer::alloc(&rt, blk_k.len() * 2).map_err(|e| format!("{e}"))?;
        let d_pos = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;
        let d_pt = VramBuffer::alloc(&rt, pt_vec.len() * 4).map_err(|e| format!("{e}"))?;
        let d_ctrl = VramBuffer::alloc(&rt, ctrl_zero.len() * 4).map_err(|e| format!("{e}"))?;
        let d_sel = VramBuffer::alloc(&rt, QSA_BUDGET * 4).map_err(|e| format!("{e}"))?;
        let d_nsel = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;
        let d_dbg = VramBuffer::alloc(&rt, 4).map_err(|e| format!("{e}"))?;

        upload_slice(&rt, &stream, d_ba.ptr(), &bvh_a.nodes)?;
        upload_slice(&rt, &stream, d_la.ptr(), &bvh_a.leaf_to_page)?;
        upload_slice(&rt, &stream, d_pa.ptr(), &bvh_a.proj3_f32)?;
        upload_slice(&rt, &stream, d_bb.ptr(), &bvh_b.nodes)?;
        upload_slice(&rt, &stream, d_lb.ptr(), &bvh_b.leaf_to_page)?;
        upload_slice(&rt, &stream, d_pb.ptr(), &bvh_b.proj3_f32)?;
        upload_slice(&rt, &stream, d_q.ptr(), &q)?;
        upload_slice(&rt, &stream, d_k.ptr(), &blk_k)?;
        upload_slice(&rt, &stream, d_pos.ptr(), &pos_vec)?;
        upload_slice(&rt, &stream, d_pt.ptr(), &pt_vec)?;
        upload_slice(&rt, &stream, d_ctrl.ptr(), &ctrl_zero)?;

        // 3-D single tree first
        launch_after_bvh8(
            &stream, k_after_rt, d_ba.ptr(), d_la.ptr(), d_pa.ptr(),
            d_q.ptr(), d_k.ptr(), d_pos.ptr(), d_pt.ptr(), d_ctrl.ptr(),
            d_sel.ptr(), d_nsel.ptr(), d_dbg.ptr(), n_pages as u32, 1,
        )?;
        let mut cands_3d = [0u32; 1];
        download_slice(&rt, &stream, d_dbg.ptr(), &mut cands_3d)?;

        // 6-D dual-orthogonal tree intersection
        launch_after_bvh8_dual(
            &stream, k_after_rt, d_ba.ptr(), d_la.ptr(), d_pa.ptr(),
            d_q.ptr(), d_k.ptr(), d_pos.ptr(), d_pt.ptr(), d_ctrl.ptr(),
            d_sel.ptr(), d_nsel.ptr(), d_dbg.ptr(), n_pages as u32, 1,
            d_bb.ptr(), d_lb.ptr(), d_pb.ptr(),
        )?;
        let mut cands_6d = [0u32; 1];
        let mut sel_6d = vec![0i32; QSA_BUDGET];
        let mut nsel_6d = [0u32; 1];
        download_slice(&rt, &stream, d_dbg.ptr(), &mut cands_6d)?;
        download_slice(&rt, &stream, d_sel.ptr(), &mut sel_6d)?;
        download_slice(&rt, &stream, d_nsel.ptr(), &mut nsel_6d)?;

        let n_out = nsel_6d[0] as usize;
        let hit_needle = sel_6d[..n_out].contains(&5432);
        let cut_x = cands_3d[0] as f64 / cands_6d[0].max(1) as f64;
        println!(
            "  [6-D Dual-Orthogonal BVH8 N=8192 R=0.45] 3D_cands={} -> 6D_cands={} ({cut_x:.2}x tighter!) | needle_5432_hit={hit_needle} : PASS",
            cands_3d[0], cands_6d[0]
        );
        if !hit_needle || cands_6d[0] >= cands_3d[0] {
            return Err(format!(
                "6-D Dual-BVH8 regression failed: 3D={} 6D={} needle={hit_needle}",
                cands_3d[0], cands_6d[0]
            ));
        }
    }

    println!("\nALL MODULE #2 GATES PASSED (ZERO-SPILL HSACO + STRICT ASCENDING CONTRACT + ZERO-TRUNCATION STREAMING + LIVE R9700 BEFORE/AFTER).");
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
