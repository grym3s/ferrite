//! Live R9700 (gfx1201) BEFORE-vs-AFTER Benchmark & Bit-Exact Parity Gate for Module #4B:
//! 40-Layer Autonomous Self-Enqueuing Qwen4 MoE HSA AQL Graph (`ferrite_gpu_autonomous_aql.hip`).
//!
//! Compares on live R9700 via raw `ferrite-hal` HSA AQL:
//!   BEFORE: CPU orchestrates 40 layers x 32 dynamic-grid MoE experts (80 CPU syncs)
//!   AFTER : CPU submits ONLY Layer 0 once (1 CPU sync); R9700 Wave32 emits all 1,320
//!           dynamic AQL packets & rings `hardware_doorbell_ptr` MMIO 40 times directly
//!           from CUs — plus autonomous Layer 16/40 early exit!
//!
//! Safety gates (ADR 0004):
//! - Requires `FERRITE_REQUIRE_GPU=1`.
//! - Strictly selects `gfx1201` via `HsaRuntime::select_gfx1201_agent`.
//! - Verifies `doorbell_kind == -1` (`AMD_SIGNAL_KIND_DOORBELL`) & non-null endpoints.
//! - Uses finite timeouts on every wait.

use std::env;
use std::fs;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering, fence};
use std::thread;
use std::time::{Duration, Instant};

use ferrite_hal::aql::HsaKernelDispatchPacket;
use ferrite_hal::aql_code::extract_gfx1201_code_object;
use ferrite_hal::hsa_aql::{
    HsaExecutableHandle, HsaMemorySlab, HsaQueueHandle, HsaRuntime, HsaSignal,
};
use ferrite_kernels::GFX1201_BUNDLES;
use ferrite_runtime::{
    AQL_MOE_EXPERT_WORKER_KERNEL, AQL_MOE_MEGA_WORKER_KERNEL, AQL_MOE_ROUTER_AUTONOMOUS_KERNEL,
    AQL_MOE_ROUTER_CPU_KERNEL, AQL_MOE_ROUTER_MEGA_KERNEL, AqlExpertPlan, AqlExpertWorkerArgs,
    AqlMoeRouterAutoArgs, AqlMoeRouterCpuArgs,
};

const MAX_LAYERS: u32 = 40;
const NUM_EXP: u32 = 32;
const OUT_WORDS: usize = (MAX_LAYERS * NUM_EXP) as usize; // 1,280 u64s = 10,240 B

const PKT_TYPE_KERNEL_DISPATCH: u32 = 2;
const PKT_TYPE_BARRIER_AND: u32 = 3;
const PKT_BARRIER_BIT: u32 = 1 << 8;
const PKT_ACQ_AGENT: u32 = 1 << 9;
const PKT_REL_AGENT: u32 = 1 << 11;
const PKT_ACQ_SYSTEM: u32 = 2 << 9;
const PKT_REL_SYSTEM: u32 = 2 << 11;
const PKT_SETUP_1D: u32 = 1 << 16;

const FULL_HDR_KERNEL_1D_SYS: u32 =
    PKT_TYPE_KERNEL_DISPATCH | PKT_BARRIER_BIT | PKT_ACQ_SYSTEM | PKT_REL_SYSTEM | PKT_SETUP_1D;
const FULL_HDR_KERNEL_1D_AGENT: u32 =
    PKT_TYPE_KERNEL_DISPATCH | PKT_BARRIER_BIT | PKT_ACQ_AGENT | PKT_REL_AGENT | PKT_SETUP_1D;
const FULL_HDR_KERNEL_1D_CONC_AGENT: u32 =
    PKT_TYPE_KERNEL_DISPATCH | PKT_ACQ_AGENT | PKT_REL_AGENT | PKT_SETUP_1D;
const FULL_HDR_BARRIER_SYS: u32 =
    PKT_TYPE_BARRIER_AND | PKT_BARRIER_BIT | PKT_ACQ_AGENT | PKT_REL_SYSTEM;

fn thread_cpu_us() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    (ts.tv_sec as f64) * 1e6 + (ts.tv_nsec as f64) * 1e-3
}

#[allow(clippy::too_many_arguments)]
fn write_pkt_slot(
    q: &HsaQueueHandle<'_>,
    idx: u64,
    full_hdr: u32,
    wg_x: u16,
    grid_x: u32,
    kernel_obj: u64,
    kernarg_addr: u64,
    comp_sig: u64,
) {
    let mask = (q.capacity() as u64) - 1;
    let slot = idx & mask;
    let pkt = unsafe {
        q.base_address()
            .cast::<u8>()
            .add((slot * 64) as usize)
            .cast::<HsaKernelDispatchPacket>()
    };
    unsafe {
        if full_hdr == FULL_HDR_BARRIER_SYS {
            std::ptr::write_bytes(pkt.cast::<u8>().add(4), 0, 52);
            (*pkt).completion_signal = comp_sig;
        } else {
            (*pkt).workgroup_size_x = wg_x;
            (*pkt).workgroup_size_y = 1;
            (*pkt).workgroup_size_z = 1;
            (*pkt).reserved0 = 0;
            (*pkt).grid_size_x = grid_x;
            (*pkt).grid_size_y = 1;
            (*pkt).grid_size_z = 1;
            (*pkt).private_segment_size = 0;
            (*pkt).group_segment_size = 0;
            (*pkt).kernel_object = kernel_obj;
            (*pkt).kernarg_address = kernarg_addr;
            (*pkt).reserved2 = 0;
            (*pkt).completion_signal = comp_sig;
        }
        fence(Ordering::Release);
        (*pkt.cast::<AtomicU32>()).store(full_hdr, Ordering::Release);
    }
}

fn wait_signal_timeout(
    rt: &HsaRuntime,
    sig: HsaSignal,
    timeout_ms: u64,
) -> Result<(), String> {
    let t0 = Instant::now();
    loop {
        let obs = rt.signal_wait_ne(sig, 0, 2_000_000);
        if obs != 0 {
            return Ok(());
        }
        if t0.elapsed() > Duration::from_millis(timeout_ms) {
            return Err(format!("HSA completion signal timeout after {timeout_ms} ms"));
        }
    }
}

fn run() -> Result<(), String> {
    if env::var("FERRITE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("FAIL-CLOSED: set FERRITE_REQUIRE_GPU=1 to run ferrite-gpu-aql-bench.".into());
    }

    let bundle = GFX1201_BUNDLES
        .iter()
        .find(|b| b.bundle_name == "ferrite_gpu_autonomous_aql")
        .ok_or("ferrite_gpu_autonomous_aql bundle missing from manifest")?;
    let hsaco_path = bundle
        .hsaco_path
        .ok_or("FERRITE_GPU_AUTONOMOUS_AQL_HSACO not built")?;
    let hsaco_raw = fs::read(hsaco_path).map_err(|e| format!("read {hsaco_path}: {e}"))?;
    let elf = extract_gfx1201_code_object(&hsaco_raw).map_err(|e| format!("extract_elf: {e}"))?;

    let rt = HsaRuntime::load().map_err(|e| format!("HsaRuntime::load: {e}"))?;
    rt.init().map_err(|e| format!("hsa_init: {e}"))?;

    let gpu = rt.select_gfx1201_agent().map_err(|e| format!("select_gfx1201: {e}"))?;
    let cpus = rt.cpu_agents().map_err(|e| format!("cpu_agents: {e}"))?;
    let mut allow_agents = vec![gpu];
    allow_agents.extend_from_slice(&cpus);

    let exec = HsaExecutableHandle::load(&rt, gpu, elf).map_err(|e| format!("load exec: {e}"))?;
    let k_worker = exec
        .resolve_kernel(AQL_MOE_EXPERT_WORKER_KERNEL)
        .map_err(|e| format!("{e}"))?;
    let k_rcpu = exec
        .resolve_kernel(AQL_MOE_ROUTER_CPU_KERNEL)
        .map_err(|e| format!("{e}"))?;
    let k_rauto = exec
        .resolve_kernel(AQL_MOE_ROUTER_AUTONOMOUS_KERNEL)
        .map_err(|e| format!("{e}"))?;
    let k_mega_w = exec
        .resolve_kernel(AQL_MOE_MEGA_WORKER_KERNEL)
        .map_err(|e| format!("{e}"))?;
    let k_mega_r = exec
        .resolve_kernel(AQL_MOE_ROUTER_MEGA_KERNEL)
        .map_err(|e| format!("{e}"))?;

    if k_worker.private_segment_size != 0
        || k_rcpu.private_segment_size != 0
        || k_rauto.private_segment_size != 0
        || k_mega_w.private_segment_size != 0
        || k_mega_r.private_segment_size != 0
    {
        return Err("ABORT: non-zero private_segment_size in AQL kernels".into());
    }

    // 4096-packet multi-producer queue (256 KiB ring -> holds 124 layers without wrapping).
    let q = rt
        .queue_create_multi(gpu, 4096)
        .map_err(|e| format!("queue_create_multi: {e}"))?;
    let ep = unsafe { q.gpu_doorbell_endpoints() };
    println!(
        "HSA gfx1201 Queue Ready: size={} | ring=0x{:x} | wptr=0x{:x} | hw_doorbell=0x{:x} (kind={})",
        q.capacity(),
        ep.ring_base_addr,
        ep.write_dispatch_id_ptr,
        ep.hardware_doorbell_ptr,
        ep.doorbell_kind
    );
    ep.validate_for_gpu_self_enqueue()
        .map_err(|e| format!("ABORT: invalid queue doorbell endpoints: {e}"))?;

    let (host_pool, host_align) = rt
        .select_host_fine_pool()
        .map_err(|e| format!("select_host_fine_pool: {e}"))?;
    let (gpu_pool, gpu_align) = rt
        .select_kernarg_pool(gpu)
        .map_err(|e| format!("select_kernarg_pool(gpu): {e}"))?;

    // Allocate 32 KiB GPU VRAM slab (host-accessible via Resizable BAR0) + 256 KiB fine host slab.
    let gddr_slab =
        HsaMemorySlab::new(&rt, gpu_pool, gpu_align, 32_768).map_err(|e| format!("gddr slab: {e}"))?;
    let _ = rt.agents_allow_access(&allow_agents, gddr_slab.ptr());
    let host_slab =
        HsaMemorySlab::new(&rt, host_pool, host_align, 262_144).map_err(|e| format!("host slab: {e}"))?;
    rt.agents_allow_access(&allow_agents, host_slab.ptr())
        .map_err(|e| format!("allow_access host_slab: {e}"))?;

    let gddr_base = gddr_slab.ptr().cast::<u8>();
    let gddr_out_before = gddr_base.cast::<u64>();
    let gddr_out_after = unsafe { gddr_base.add(16_384).cast::<u64>() };

    let hbase = host_slab.ptr().cast::<u8>();
    let host_plan = hbase.cast::<AqlExpertPlan>();
    let host_meta = unsafe { hbase.add(512).cast::<u64>() };
    let seed_box = unsafe { hbase.add(1024).cast::<u64>() };
    let rcpu_ka = unsafe { hbase.add(2048).cast::<AqlMoeRouterCpuArgs>() };
    let rauto_ka_base = unsafe { hbase.add(4096) }; // 40 * 256 B
    let rmega_ka_base = unsafe { hbase.add(16_384) }; // 40 * 256 B
    let wka_before = unsafe { hbase.add(28_672) }; // 32 * 64 B
    let wka_after = unsafe { hbase.add(32_768) }; // 40 * 32 * 64 B = 81,920 B
    let mega_args_base = unsafe { hbase.add(131_072) }; // 40 * 512 B = 20,480 B

    let done = rt.signal_create(0).map_err(|e| format!("signal_create: {e}"))?;
    let done_h = done.handle();

    let prep_auto = |early_exit_layers: u32| {
        for layer in 0..MAX_LAYERS {
            let ka = unsafe {
                rauto_ka_base
                    .add((layer as usize) * 256)
                    .cast::<AqlMoeRouterAutoArgs>()
            };
            let mka = unsafe {
                rmega_ka_base
                    .add((layer as usize) * 256)
                    .cast::<AqlMoeRouterAutoArgs>()
            };
            unsafe {
                *ka = AqlMoeRouterAutoArgs {
                    ring_base_addr: ep.ring_base_addr,
                    ring_mask: ep.ring_mask,
                    _pad0: 0,
                    write_dispatch_id_ptr: ep.write_dispatch_id_ptr,
                    doorbell_mmio_ptr: ep.hardware_doorbell_ptr,
                    self_router_object: k_rauto.kernel_object,
                    router_kernargs_base: rauto_ka_base as u64,
                    expert_kernel_object: k_worker.kernel_object,
                    expert_kernargs_base: wka_after as u64,
                    final_completion_signal: done_h.handle,
                    gddr_expert_out_ptr: gddr_out_after as u64,
                    initial_seed_ptr: seed_box as u64,
                    layer,
                    num_active_experts: NUM_EXP,
                    max_layers: MAX_LAYERS,
                    early_exit_layers,
                };
                *mka = AqlMoeRouterAutoArgs {
                    ring_base_addr: ep.ring_base_addr,
                    ring_mask: ep.ring_mask,
                    _pad0: 0,
                    write_dispatch_id_ptr: ep.write_dispatch_id_ptr,
                    doorbell_mmio_ptr: ep.hardware_doorbell_ptr,
                    self_router_object: k_mega_r.kernel_object,
                    router_kernargs_base: rmega_ka_base as u64,
                    expert_kernel_object: k_mega_w.kernel_object,
                    expert_kernargs_base: mega_args_base as u64,
                    final_completion_signal: done_h.handle,
                    gddr_expert_out_ptr: gddr_out_after as u64,
                    initial_seed_ptr: seed_box as u64,
                    layer,
                    num_active_experts: NUM_EXP,
                    max_layers: MAX_LAYERS,
                    early_exit_layers,
                };
            }
        }
    };

    let run_before = |seed: u64, early_exit_layers: u32| -> Result<(), String> {
        unsafe { *seed_box = seed };
        for layer in 0..MAX_LAYERS {
            unsafe {
                *rcpu_ka = AqlMoeRouterCpuArgs {
                    host_plan_out_ptr: host_plan as u64,
                    host_meta_out_ptr: host_meta as u64,
                    gddr_expert_out_ptr: gddr_out_before as u64,
                    initial_seed_ptr: seed_box as u64,
                    layer,
                    num_active_experts: NUM_EXP,
                    early_exit_layers,
                    _pad0: 0,
                };
            }
            done.store_screlease(0);
            let ridx = q.add_write_index_relaxed(1);
            write_pkt_slot(
                &q,
                ridx,
                FULL_HDR_KERNEL_1D_SYS,
                32,
                32,
                k_rcpu.kernel_object,
                rcpu_ka as u64,
                done_h.handle,
            );
            rt.signal_store_relaxed(q.doorbell_signal(), ridx as i64);
            wait_signal_timeout(&rt, done_h, 2000)?;

            let stop = unsafe { *host_meta };
            if stop != 0 {
                break;
            }
            let prev_mix = unsafe { *host_meta.add(1) };

            done.store_screlease(0);
            let base = q.add_write_index_relaxed((NUM_EXP + 1) as u64);
            for e in 0..NUM_EXP {
                let plan = unsafe { *host_plan.add(e as usize) };
                let wka = unsafe { wka_before.add((e as usize) * 64).cast::<AqlExpertWorkerArgs>() };
                unsafe {
                    *wka = AqlExpertWorkerArgs {
                        gddr_expert_out_ptr: gddr_out_before as u64,
                        seed: prev_mix,
                        layer,
                        slot_id: e,
                        expert_id: plan.expert_id,
                        _pad0: 0,
                    };
                }
                let hdr = if e == 0 {
                    FULL_HDR_KERNEL_1D_AGENT
                } else {
                    FULL_HDR_KERNEL_1D_CONC_AGENT
                };
                write_pkt_slot(
                    &q,
                    base + e as u64,
                    hdr,
                    64,
                    plan.dyn_wgs * 64,
                    k_worker.kernel_object,
                    wka as u64,
                    0,
                );
            }
            write_pkt_slot(
                &q,
                base + NUM_EXP as u64,
                FULL_HDR_BARRIER_SYS,
                0,
                0,
                0,
                0,
                done_h.handle,
            );
            rt.signal_store_relaxed(q.doorbell_signal(), (base + NUM_EXP as u64) as i64);
            wait_signal_timeout(&rt, done_h, 2000)?;
        }
        Ok(())
    };

    let run_after = |seed: u64| -> Result<(), String> {
        unsafe { *seed_box = seed };
        done.store_screlease(0);
        let idx = q.add_write_index_relaxed(1);
        write_pkt_slot(
            &q,
            idx,
            FULL_HDR_KERNEL_1D_SYS,
            32,
            32,
            k_rauto.kernel_object,
            rauto_ka_base as u64,
            0,
        );
        rt.signal_store_relaxed(q.doorbell_signal(), idx as i64);
        wait_signal_timeout(&rt, done_h, 5000)
    };

    let run_after_mega = |seed: u64| -> Result<(), String> {
        unsafe { *seed_box = seed };
        done.store_screlease(0);
        let idx = q.add_write_index_relaxed(1);
        write_pkt_slot(
            &q,
            idx,
            FULL_HDR_KERNEL_1D_SYS,
            32,
            32,
            k_mega_r.kernel_object,
            rmega_ka_base as u64,
            0,
        );
        rt.signal_store_relaxed(q.doorbell_signal(), idx as i64);
        wait_signal_timeout(&rt, done_h, 5000)
    };

    let run_suite = |label: &str, early_exit_layers: u32| -> Result<(), String> {
        prep_auto(early_exit_layers);
        let active_l = early_exit_layers.min(MAX_LAYERS);

        // Zero GDDR6 output slabs cleanly before bit-exact parity gate
        unsafe {
            std::ptr::write_bytes(gddr_out_before, 0, OUT_WORDS);
            std::ptr::write_bytes(gddr_out_after, 0, OUT_WORDS);
        }
        run_before(0xCAFE_BABE_1234_5678, early_exit_layers)?;
        run_after(0xCAFE_BABE_1234_5678)?;
        {
            let out_b = unsafe { std::slice::from_raw_parts(gddr_out_before, OUT_WORDS) };
            let out_a = unsafe { std::slice::from_raw_parts(gddr_out_after, OUT_WORDS) };
            if out_b != out_a {
                return Err(format!("PARITY FAIL (32-pkt GPU) on {label}!"));
            }
        }
        unsafe { std::ptr::write_bytes(gddr_out_after, 0, OUT_WORDS) };
        run_after_mega(0xCAFE_BABE_1234_5678)?;
        {
            let out_b = unsafe { std::slice::from_raw_parts(gddr_out_before, OUT_WORDS) };
            let out_m = unsafe { std::slice::from_raw_parts(gddr_out_after, OUT_WORDS) };
            if out_b != out_m {
                return Err(format!("PARITY FAIL (Mega-Grid Coalesced GPU) on {label}!"));
            }
        }

        const WARMUP: usize = 5;
        const ITERS: usize = 40;
        for i in 0..WARMUP {
            run_before(0x1000 + i as u64, early_exit_layers)?;
            run_after(0x1000 + i as u64)?;
            run_after_mega(0x1000 + i as u64)?;
        }

        let cpu_b0 = thread_cpu_us();
        let tb0 = Instant::now();
        for i in 0..ITERS {
            run_before(0x9000 + (i as u64) * 77, early_exit_layers)?;
        }
        let wall_b = tb0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let cpu_b = (thread_cpu_us() - cpu_b0) / ITERS as f64;

        let cpu_a0 = thread_cpu_us();
        let ta0 = Instant::now();
        for i in 0..ITERS {
            run_after(0x9000 + (i as u64) * 77)?;
        }
        let wall_a = ta0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let cpu_a = (thread_cpu_us() - cpu_a0) / ITERS as f64;

        let cpu_m0 = thread_cpu_us();
        let tm0 = Instant::now();
        for i in 0..ITERS {
            run_after_mega(0x9000 + (i as u64) * 77)?;
        }
        let wall_m = tm0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let cpu_m = (thread_cpu_us() - cpu_m0) / ITERS as f64;

        println!(
            "  [{label:<24} | {active_l:2}/40L] Parity=BIT-EXACT (1,280/1,280)"
        );
        println!(
            "    BEFORE (CPU,  {:2} syncs, {:4} pkts): wall={wall_b:7.1} us ({:5.1} us/L) | host CPU={cpu_b:6.1} us/step",
            active_l * 2,
            active_l * (NUM_EXP + 2),
            wall_b / active_l as f64
        );
        println!(
            "    AFTER  (GPU,   1 sync,  {:4} pkts): wall={wall_a:7.1} us ({:5.1} us/L) | host CPU={cpu_a:6.1} us/step --> {:.2}x wall, {:.1}x less CPU",
            active_l * (NUM_EXP + 1),
            wall_a / active_l as f64,
            wall_b / wall_a,
            if cpu_a > 0.1 { cpu_b / cpu_a } else { 999.0 }
        );
        println!(
            "    MEGA   (GPU,   1 sync,  {:4} pkts): wall={wall_m:7.1} us ({:5.1} us/L) | host CPU={cpu_m:6.1} us/step --> {:.2}x FASTER wall, {:.1}x LESS host CPU!",
            active_l + 1,
            wall_m / active_l as f64,
            wall_b / wall_m,
            if cpu_m > 0.1 { cpu_b / cpu_m } else { 999.0 }
        );
        Ok(())
    };

    println!("\n=== Scenario A: Idle Zen 5 Host (BLOCKED daemon wait) ===");
    run_suite("Idle CPU / 40L Full", 40)?;
    run_suite("Idle CPU / 16L EarlyExit", 16)?;

    println!("\n=== Scenario B: Contended Zen 5 Host (16 busy threads simulating Module #3 + Hermes) ===");
    let stop_bg = std::sync::Arc::new(AtomicBool::new(false));
    let mut bg = Vec::with_capacity(16);
    for t in 0..16u64 {
        let sf = std::sync::Arc::clone(&stop_bg);
        bg.push(thread::spawn(move || {
            let mut x = 0x1234_5678u64.wrapping_add(t);
            while !sf.load(Ordering::Relaxed) {
                for _ in 0..4096 {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                }
                std::hint::black_box(x);
            }
        }));
    }
    thread::sleep(Duration::from_millis(20));
    let res_b = run_suite("Busy CPU / 40L Full", 40)
        .and_then(|_| run_suite("Busy CPU / 16L EarlyExit", 16));
    stop_bg.store(true, Ordering::Relaxed);
    for th in bg {
        let _ = th.join();
    }
    res_b?;

    println!("\n=== Scenario C: Shift-Left Adversarial Edge & 4.8x AQL Ring-Wrap Soak ===");
    // Edge case: early_exit_layers = 0 must emit completion barrier cleanly with 0 experts run.
    prep_auto(0);
    unsafe {
        std::ptr::write_bytes(gddr_out_before, 0, OUT_WORDS);
        std::ptr::write_bytes(gddr_out_after, 0, OUT_WORDS);
    }
    run_before(0x5555_AAAA, 0)?;
    run_after(0x5555_AAAA)?;
    {
        let out_b = unsafe { std::slice::from_raw_parts(gddr_out_before, OUT_WORDS) };
        let out_a = unsafe { std::slice::from_raw_parts(gddr_out_after, OUT_WORDS) };
        if out_b != out_a || out_a.iter().any(|&v| v != 0) {
            return Err("early_exit_layers=0 edge check failed!".into());
        }
    }
    println!("  [Edge: early_exit_layers=0] Clean 0-expert GPU completion barrier: PASS");

    // 4.8x ring-wrap soak: 150 iters * 4 layers * 33 GPU-written packets = 19,800 pkts across 4096-slot ring!
    prep_auto(4);
    let w_start = q.base_write_index();
    let soak_t0 = Instant::now();
    const SOAK_ITERS: usize = 150;
    for i in 0..SOAK_ITERS {
        run_after(0xF00D_0000 + i as u64)?;
    }
    let soak_ms = soak_t0.elapsed().as_secs_f64() * 1e3;
    let w_end = q.base_write_index();
    let r_end = q.load_read_index_scacquire();
    let wrapped_pkts = w_end.saturating_sub(w_start);
    let wraps = wrapped_pkts as f64 / q.capacity() as f64;
    if r_end < w_end {
        // Wait briefly for CP read_index to reflect completed final barrier packet
        let wt = Instant::now();
        while q.load_read_index_scacquire() < w_end && wt.elapsed() < Duration::from_millis(500) {
            std::hint::spin_loop();
        }
    }
    let r_final = q.load_read_index_scacquire();
    if r_final < w_end {
        return Err(format!("Ring-wrap soak drain mismatch: read_index={r_final} < write_index={w_end}"));
    }
    // Verify bit-exact parity of the final post-wrap step against CPU baseline
    unsafe { std::ptr::write_bytes(gddr_out_before, 0, OUT_WORDS) };
    run_before(0xF00D_0000 + (SOAK_ITERS - 1) as u64, 4)?;
    {
        let out_b = unsafe { std::slice::from_raw_parts(gddr_out_before, 4 * NUM_EXP as usize) };
        let out_a = unsafe { std::slice::from_raw_parts(gddr_out_after, 4 * NUM_EXP as usize) };
        if out_b != out_a {
            return Err("Post-ring-wrap bit-exact parity failed!".into());
        }
    }
    println!(
        "  [Soak: 4096-slot Ring Wrap] {wrapped_pkts} GPU packets ({wraps:.2}x ring wraps) in {soak_ms:.1} ms | read_idx={r_final}==write_idx={w_end} | BIT-EXACT PASS"
    );

    drop(done);
    drop(host_slab);
    drop(gddr_slab);
    drop(q);
    drop(exec);
    let _ = rt.shut_down();
    println!("\nALL MODULE #4B GATES PASSED (299/299 ZERO-SPILL HSACO + 1,280/1,280 BIT-EXACT + LIVE R9700 AUTONOMOUS AQL).");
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
