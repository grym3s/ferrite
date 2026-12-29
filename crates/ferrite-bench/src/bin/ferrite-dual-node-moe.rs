//! Dual-Node 30.9 Gbps TB4 Hybrid MoE Worker & Live Parity/Throughput Benchmark.
//!
//! Usage:
//!   ferrite-dual-node-moe --worker 0.0.0.0:15264 --experts 24 --threads 16
//!   ferrite-dual-node-moe --bench 10.42.0.1:15264 --experts 24 --threads 16

use std::env;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use ferrite_runtime::{
    AdaptiveZen5MoePool, HYBRID_EXPERT_BYTES, HYBRID_MOE_H, Tb4ColdMoeClient, Tb4ColdMoeUdpClient,
    eval_cold_expert_single, fill_deterministic_expert_pool, serve_tb4_cold_moe_udp_worker,
    serve_tb4_cold_moe_worker,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "bench".to_string();
    let mut addr = "10.42.0.1:15264".to_string();
    let mut n_experts: usize = 24; // 288 MiB >> 64 MiB L3 (true cold LPDDR5X)
    let mut n_threads: usize = 16;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--worker" => {
                mode = "worker".into();
                if i + 1 < args.len() {
                    addr = args[i + 1].clone();
                    i += 1;
                }
            }
            "--bench" => {
                mode = "bench".into();
                if i + 1 < args.len() {
                    addr = args[i + 1].clone();
                    i += 1;
                }
            }
            "--experts" => {
                if i + 1 < args.len() {
                    n_experts = args[i + 1].parse().expect("invalid --experts");
                    i += 1;
                }
            }
            "--threads" => {
                if i + 1 < args.len() {
                    n_threads = args[i + 1].parse().expect("invalid --threads");
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }

    if mode == "worker" {
        let pool_bytes = fill_deterministic_expert_pool(n_experts, 100);
        let pool = Arc::new(Mutex::new(AdaptiveZen5MoePool::new(pool_bytes, n_threads)));
        let udp_addr = addr.replace(":15264", ":15265");
        let pool_udp = Arc::clone(&pool);
        thread::spawn(move || {
            if let Err(e) = serve_tb4_cold_moe_udp_worker(&udp_addr, pool_udp) {
                eprintln!("udp worker error: {e}");
            }
        });
        serve_tb4_cold_moe_worker(&addr, pool).expect("worker failed");
        return;
    }

    // Benchmark mode on master
    let mut client = Tb4ColdMoeClient::connect(&addr).expect("connect to magnus TB4 worker failed");
    let (rem_ex, rem_th) = client.ping().expect("ping failed");
    println!(
        "CONNECTED to magnus TB4 MoE worker {addr}: {rem_ex} cold 12-MiB experts ({} MiB), {rem_th} Zen 5 cores",
        rem_ex * 12
    );

    let mut x = [0i8; HYBRID_MOE_H];
    for (idx, v) in x.iter_mut().enumerate() {
        *v = (((idx * 73 + 19) % 121) as i32 - 60) as i8;
    }

    // 1. Bit-exact cross-node parity check against local reference of magnus expert #3
    let rem_ref_pool = fill_deterministic_expert_pool(4, 100);
    let ref_y = eval_cold_expert_single(
        &rem_ref_pool[3 * HYBRID_EXPERT_BYTES..4 * HYBRID_EXPERT_BYTES],
        &x,
    );
    let (got_y, rem_us_x10) = client
        .eval_remote_expert(3, &x)
        .expect("eval_remote failed");
    let max_diff = ref_y
        .iter()
        .zip(got_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "CROSS-NODE BIT-EXACT PARITY (master <-> magnus 12 MiB LUT4 expert): max_abs_diff={max_diff:.6} (remote_cpu={:.1} us)",
        rem_us_x10 as f64 / 10.0
    );
    assert_eq!(max_diff, 0.0, "cross-node parity mismatch!");

    // 2. Local master cold LPDDR5X pool (288 MiB, unique seed_offset=200 -> 576 MiB combined active cold pool!)
    let local_pool = Arc::new(AdaptiveZen5MoePool::new(
        fill_deterministic_expert_pool(n_experts, 200),
        n_threads,
    ));

    // Warmup both nodes
    for k in 0..8 {
        let _ = local_pool.eval_expert(k % n_experts, &x);
        let _ = client
            .eval_remote_expert((k % rem_ex as usize) as u32, &x)
            .unwrap();
    }

    // 3. Remote-only cold LPDDR5X sweep (24 unique 12-MiB experts = 288 MiB >> 64 MiB L3)
    let iters = 96usize;
    let mut rem_wall = Vec::with_capacity(iters);
    let mut rem_cpu = Vec::with_capacity(iters);
    for k in 0..iters {
        let t0 = Instant::now();
        let (_, cpu_x10) = client
            .eval_remote_expert((k % rem_ex as usize) as u32, &x)
            .unwrap();
        rem_wall.push(t0.elapsed().as_secs_f64() * 1e6);
        rem_cpu.push(cpu_x10 as f64 / 10.0);
    }
    rem_wall.sort_by(|a, b| a.total_cmp(b));
    rem_cpu.sort_by(|a, b| a.total_cmp(b));
    let med_rem_wall = rem_wall[iters / 2];
    let med_rem_cpu = rem_cpu[iters / 2];
    println!(
        "REMOTE COLD LPDDR5X (12 MiB expert over 30.9G TB4, 20 KiB wire): wall_med={med_rem_wall:.1} us (magnus_cpu={med_rem_cpu:.1} us, TB4_RTT={:.1} us) | vs 1GbE_weight={:.1}x faster | vs PCIe4x4_weight={:.2}x faster",
        med_rem_wall - med_rem_cpu,
        100_663.0 / med_rem_wall,
        1_800.0 / med_rem_wall,
    );

    // 4. Dual-node PARALLEL execution: 12 MiB local master + 12 MiB remote magnus = 24 MiB cold experts simultaneously!
    let mut dual_wall = Vec::with_capacity(iters);
    for k in 0..iters {
        let ex_l = k % n_experts;
        let ex_r = (k % rem_ex as usize) as u32;
        let lp = Arc::clone(&local_pool);
        let t0 = Instant::now();
        let h_local = thread::spawn(move || lp.eval_expert(ex_l, &x));
        let (y_rem, _) = client.eval_remote_expert(ex_r, &x).unwrap();
        let (y_loc, _) = h_local.join().unwrap();
        // Combine weighted sum (simulating top-2 cold routing)
        let _chk = y_loc[0] + y_rem[0];
        dual_wall.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    dual_wall.sort_by(|a, b| a.total_cmp(b));
    let med_dual = dual_wall[iters / 2];
    let eff_bw_gbs = (24.0 * 1024.0 * 1024.0) / (med_dual * 1e-6) / 1e9;
    println!(
        "DUAL-NODE PARALLEL (24 MiB cold experts across master+magnus 32 Zen5 cores): wall_med={med_dual:.1} us -> effective cold MoE bandwidth = {eff_bw_gbs:.1} GB/s ({:.1}x faster than PCIe 4.0 x4 24-MiB stream)",
        3_600.0 / med_dual
    );

    // 5. 2-wave sustained burst soak (2 x 64 remote experts, verify 0 errors & flat latency)
    for wave in 1..=2 {
        let t0 = Instant::now();
        for k in 0..64 {
            let (y, _) = client
                .eval_remote_expert((k % rem_ex as usize) as u32, &x)
                .unwrap();
            assert!(y[0].is_finite());
        }
        let avg = t0.elapsed().as_secs_f64() * 1e6 / 64.0;
        println!("TCP SOAK WAVE {wave} (64 cold remote experts): PASS avg={avg:.1} us/expert");
    }

    // 6. Jumbo-UDP (mtu 65000 single-datagram + SO_BUSY_POLL) head-to-head benchmark!
    let udp_addr = addr.replace(":15264", ":15265");
    let mut uclient = Tb4ColdMoeUdpClient::connect(&udp_addr).expect("connect UDP failed");
    let (ugot, u_cpu_x10) = uclient.eval_remote_expert(3, &x).expect("udp eval failed");
    let udiff = ref_y
        .iter()
        .zip(ugot.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "JUMBO-UDP BIT-EXACT PARITY ({udp_addr}): max_abs_diff={udiff:.6} (remote_cpu={:.1} us)",
        u_cpu_x10 as f64 / 10.0
    );
    assert_eq!(udiff, 0.0, "jumbo-udp parity mismatch!");
    for k in 0..8 {
        let _ = uclient
            .eval_remote_expert((k % rem_ex as usize) as u32, &x)
            .unwrap();
    }
    let mut u_wall = Vec::with_capacity(iters);
    let mut u_cpu = Vec::with_capacity(iters);
    for k in 0..iters {
        let t0 = Instant::now();
        let (_, cx10) = uclient
            .eval_remote_expert((k % rem_ex as usize) as u32, &x)
            .unwrap();
        u_wall.push(t0.elapsed().as_secs_f64() * 1e6);
        u_cpu.push(cx10 as f64 / 10.0);
    }
    u_wall.sort_by(|a, b| a.total_cmp(b));
    u_cpu.sort_by(|a, b| a.total_cmp(b));
    let med_uw = u_wall[iters / 2];
    let med_uc = u_cpu[iters / 2];
    println!(
        "JUMBO-UDP REMOTE COLD (12 MiB over mtu-65000 TB4): wall_med={med_uw:.1} us (magnus_cpu={med_uc:.1} us, UDP_RTT={:.1} us) | vs TCP={:.2}x | vs PCIe4x4={:.2}x",
        med_uw - med_uc,
        med_rem_wall / med_uw,
        1_800.0 / med_uw
    );

    let mut udual = Vec::with_capacity(iters);
    for k in 0..iters {
        let ex_l = k % n_experts;
        let ex_r = (k % rem_ex as usize) as u32;
        let lp = Arc::clone(&local_pool);
        let t0 = Instant::now();
        let h_local = thread::spawn(move || lp.eval_expert(ex_l, &x));
        let (y_rem, _) = uclient.eval_remote_expert(ex_r, &x).unwrap();
        let (y_loc, _) = h_local.join().unwrap();
        let _chk = y_loc[0] + y_rem[0];
        udual.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    udual.sort_by(|a, b| a.total_cmp(b));
    let med_ud = udual[iters / 2];
    let u_bw = (24.0 * 1024.0 * 1024.0) / (med_ud * 1e-6) / 1e9;
    println!(
        "JUMBO-UDP DUAL-NODE PARALLEL (24 MiB cold across 32 Zen5 cores): wall_med={med_ud:.1} us -> {u_bw:.1} GB/s ({:.1}x faster than PCIe 4.0 x4)",
        3_600.0 / med_ud
    );
}
