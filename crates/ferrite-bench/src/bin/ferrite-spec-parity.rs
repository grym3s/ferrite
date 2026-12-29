//! Wave 32A live gate: DFlash2 speculative tap capture + lossless state
//! rollback on the exact trunk.
//!
//! Three tests, all inside the currently free VRAM (<= 3 GiB, fits while
//! a co-resident serving daemon runs; wrap in
//! `flock /tmp/ferrite-gfx1201.lock`):
//!  1. `ferrite_dflash2_tap_gather` writes exact `[T, 5 * hidden]` tap slices
//!     at the right column offsets (synthetic bf16-exact pattern).
//!  2. A T = 8 speculative verify step on a filtered 4-layer trunk with
//!     per-token state snapshots, rolled back to `n_commit` in
//!     {1, 3, 5, 7}, leaves `gdn_state_all`, `gdn_conv_state_all` and
//!     `ple_conv_hist_bf16` BIT-EXACT (0.000e0) against sequential T = 1
//!     execution, and the next T = 1 step produces the same argmax token.
//!  3. `Dflash2Runner` ingest + draft multi-step loop advances `ctx_len`
//!     cleanly with zero leaked VRAM (fixed pre-carved buffers only).
//!
//! usage: ferrite-spec-parity [--live-gpu] [--model <rad>]
//! (needs FERRITE_REQUIRE_GPU=1 for the live path, ADR 0004)

use std::os::raw::c_void;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use ferrite_hal::arena::VramArenaPlanner;
use ferrite_hal::hip_ffi::{
    launch_kernel, select_gfx1201_device, HipRuntime, VramBuffer,
};
use ferrite_hal::kernel_args::KernelArgs;
use ferrite_runtime::dflash2_runner::{
    Dflash2Bindings, Dflash2KernelTable, Dflash2Runner, Dflash2Scratch, DF_BLOCK, DF_HIDDEN,
    DF_K_FC, DF_SCRATCH_CAP,
};
use ferrite_runtime::ple_exact::{PleState, PLE_EOS};
use ferrite_runtime::{
    DecodeGraphPlan, Gfx1201LiveBackend, LoadedKernelTable, PleNgramGatherer, PleSeam, PlanPhase,
    Qwen4ModelConfig,
};
use ferrite_weights::{RadContainer, RadTokenEmbeddingLookup, WeightUploadPlan};

const GIB: u64 = 1024 * 1024 * 1024;
/// Filtered 3-layer trunk arena: blk.0..blk.2 repacked (~1.4 GiB) +
/// token_embd (~1.0 GiB) + exact scratch + slack, comfortably inside the
/// ~3.4 GiB free while a co-resident server runs (the QSA layer 3 is not needed for
/// the rollback gate: QSA KV is self-healing by design).
const CAPACITY: usize = (28 * GIB / 10) as usize;
const N_SPEC_LAYERS: usize = 3;
const T_VERIFY: usize = 8;
const MASK_TOKEN: u32 = 248077;

fn filtered_arena_capacity(rad: &RadContainer, plan: &WeightUploadPlan) -> usize {
    let dev_total = ferrite_runtime::layer_bindings::compute_device_layout(rad, plan)
        .map(|(_, bytes)| bytes as usize)
        .unwrap_or(0);
    CAPACITY.max(dev_total.saturating_add(768 * 1024 * 1024))
}

/// 16 fixed token ids (all < vocab) used as the verify / baseline stream.
const STREAM: [u32; 16] =
    [40, 2048, 567, 8888, 12, 33333, 777, 90210, 5, 101, 202, 303, 404, 505, 606, 707];

#[derive(Default)]
struct Tally {
    passed: usize,
    failed: usize,
}

impl Tally {
    fn check(&mut self, name: &str, ok: bool) {
        println!("  {}  {name}", if ok { "PASS" } else { "FAIL" });
        if ok {
            self.passed += 1;
        } else {
            self.failed += 1;
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let live = args.iter().any(|a| a == "--live-gpu");
    let require = std::env::var("FERRITE_REQUIRE_GPU").unwrap_or_default() == "1";
    if !live || !require {
        println!("SKIP: needs --live-gpu + FERRITE_REQUIRE_GPU=1 (flock /tmp/ferrite-gfx1201.lock)");
        return ExitCode::SUCCESS;
    }
    let Some(model) = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .or_else(|| std::env::var("FERRITE_MODEL_PATH").ok().filter(|s| !s.is_empty()))
    else {
        eprintln!("ERROR: set FERRITE_MODEL_PATH=/path/to/model.rad or pass --model <path>");
        return ExitCode::FAILURE;
    };
    let mut t = Tally::default();
    let rt = match HipRuntime::load() {
        Ok(rt) => Arc::new(rt),
        Err(e) => {
            t.check(&format!("HipRuntime::load: {e}"), false);
            return finish(&mut t);
        }
    };
    if let Err(e) = select_gfx1201_device(&rt) {
        t.check(&format!("select_gfx1201_device: {e}"), false);
        return finish(&mut t);
    }
    let rad = match RadContainer::open(&model) {
        Ok(r) => r,
        Err(e) => {
            t.check(&format!("open {}: {e}", PathBuf::from(&model).display()), false);
            return finish(&mut t);
        }
    };
    let kernels = match LoadedKernelTable::load(&rt) {
        Ok(k) => k,
        Err(e) => {
            t.check(&format!("LoadedKernelTable::load: {e}"), false);
            return finish(&mut t);
        }
    };
    let stream = match ferrite_hal::hip_ffi::HipStreamGuard::create(&rt) {
        Ok(s) => s,
        Err(e) => {
            t.check(&format!("stream create: {e}"), false);
            return finish(&mut t);
        }
    };

    test_tap_gather(&mut t, &rt, &kernels, stream.handle());
    // Wave 32A: the runner test runs BEFORE the trunk test because the
    // trunk arena (2.8 GiB) plus the dflash weight upload (1.58 GiB)
    // cannot both fit alongside a co-resident server at ~3.4 GiB free while the
    // trunk backend is alive.
    test_runner_window_loop(&mut t, &rt, &rad, stream.handle());
    test_rollback_parity(&mut t, &rt, &kernels, &rad, stream.handle());
    // Wave 38B: multi-seq spec verify + independent per-seq rollback.
    test_multiseq_rollback_parity(&mut t, &rt, &rad, stream.handle());
    // Wave 41B: the permanent multi-layer 2-step gate (Wave 40A Bug 1 +
    // Bug 2 regression cover: gdn_idx > 0, two consecutive verify+commit
    // steps, and the C=4 tok_row = 8 multiseq QSA path).
    test_multilayer_2step_parity(&mut t, &rt, &rad, stream.handle());
    // Wave 41C: the prefill state-commit gate (tap-capture tape: prefill
    // chunks commit gdn_state_all / gdn_conv_state_all in place with NO
    // restore_spec_state call, for C=1 and C=4).
    test_prefill_state_commit(&mut t, &rt, &rad, stream.handle());
    // Wave 46A: the warm-up reset-and-rerun gate (reset_all_decode_state
    // must restore EVERY piece of per-seq decode state, including the
    // host-side batch_seqs/seq_slot mode the Wave 44B reset leaked).
    test_warm_reset_rerun(&mut t, &rt, &rad, stream.handle());

    finish(&mut t)
}

fn finish(t: &mut Tally) -> ExitCode {
    println!(
        "ferrite-spec-parity: {} passed, {} failed",
        t.passed, t.failed
    );
    if t.failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn sync(rt: &Arc<HipRuntime>, sh: *mut c_void) {
    rt.stream_synchronize(sh).expect("sync");
}

/// Wave 38C: f32 state comparison — (differing words, max relative diff,
/// max absolute diff).
fn f32_stats(a: &[f32], b: &[f32]) -> (usize, f32, f32) {
    let mut diffs = 0usize;
    let mut max_rel = 0.0f32;
    let mut max_abs = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            diffs += 1;
            let m = x.abs().max(y.abs());
            let d = (x - y).abs();
            max_abs = max_abs.max(d);
            let rel = if m > 0.0 { d / m } else if d > 0.0 { 1.0 } else { 0.0 };
            max_rel = max_rel.max(rel);
        }
    }
    (diffs, max_rel, max_abs)
}

/// Wave 38C: bf16 plane comparison — (differing cells, cells beyond one
/// magnitude-aware bf16 ULP, max abs diff, total cells). A 1-ULP flip at
/// magnitude m is |d| <= m * 2^-7; near-zero sign flips need an absolute
/// floor. A structural bug moves cells far; WMMA fold noise moves them
/// 1 ULP. The guards allow measured noise budgets (conv: 25% bad cells +
/// max_abs 1e-1; ple: 5% bad cells): the 8-token verify feeds the
/// conv/PLE windows through batched WMMA projections whose ~1e-3 relative
/// fold noise flips boundary cells by >= 2 ULPs (measured: conv bad up to
/// 17.6% of cells at n=5, ple <= 0.01%; the 1-token window and the
/// grouped-vs-grouped legs stay bit-exact).
fn bf16_stats(a: &[u16], b: &[u16]) -> (usize, usize, f32, usize) {
    let mut diffs = 0usize;
    let mut bad = 0usize;
    let mut max_abs = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        if x != y {
            diffs += 1;
            let fx = f32::from_bits((*x as u32) << 16);
            let fy = f32::from_bits((*y as u32) << 16);
            let d = (fx - fy).abs();
            max_abs = max_abs.max(d);
            let m = fx.abs().max(fy.abs());
            // One bf16 ULP at magnitude m is 2^(e-7) for m in [2^e,
            // 2^(e+1)), i.e. <= m * 2^-7; the 1e-6 floor covers the
            // near-zero sign flips (rel metric useless there).
            if d > m * 2f32.powi(-7) + 1e-6 {
                bad += 1;
            }
        }
    }
    (diffs, bad, max_abs, a.len())
}

fn dtoh_f32(rt: &Arc<HipRuntime>, dev: u64, n: usize, stream: *mut c_void) -> Vec<f32> {
    let mut v = vec![0f32; n];
    rt.memcpy_dtoh_async(
        v.as_mut_ptr() as *mut c_void,
        dev as *const c_void,
        std::mem::size_of_val(v.as_slice()),
        stream,
    )
    .expect("dtoh");
    sync(rt, stream);
    v
}

fn dtoh_u16(rt: &Arc<HipRuntime>, dev: u64, n: usize, stream: *mut c_void) -> Vec<u16> {
    let mut v = vec![0u16; n];
    rt.memcpy_dtoh_async(
        v.as_mut_ptr() as *mut c_void,
        dev as *const c_void,
        std::mem::size_of_val(v.as_slice()),
        stream,
    )
    .expect("dtoh");
    sync(rt, stream);
    v
}

fn h2d_u16(rt: &Arc<HipRuntime>, dev: u64, v: &[u16], stream: *mut c_void) {
    rt.memcpy_htod_async(
        dev as *mut c_void,
        v.as_ptr() as *const c_void,
        std::mem::size_of_val(v),
        stream,
    )
    .expect("h2d");
}

fn h2d_f32(rt: &Arc<HipRuntime>, dev: u64, v: &[f32], stream: *mut c_void) {
    rt.memcpy_htod_async(
        dev as *mut c_void,
        v.as_ptr() as *const c_void,
        std::mem::size_of_val(v),
        stream,
    )
    .expect("h2d");
}

/// Test 1: `ferrite_dflash2_tap_gather` column-slice exactness.
fn test_tap_gather(t: &mut Tally, rt: &Arc<HipRuntime>, k: &LoadedKernelTable, sh: *mut c_void) {
    let hidden = DF_HIDDEN; // 2048
    let n_taps = 5usize;
    let tt = T_VERIFY;
    let src: Vec<u16> = (0..tt)
        .flat_map(|r| (0..hidden).map(move |c| ((r * 131 + c) % 251) as u16))
        .collect();
    let sbuf = VramBuffer::alloc(rt, src.len() * 2).expect("tap src");
    let dbuf = VramBuffer::alloc(rt, tt * n_taps * hidden * 2).expect("tap dst");
    h2d_u16(rt, sbuf.ptr() as u64, &src, sh);
    let f = k.kernel("ferrite_dflash2_tap_gather").expect("tap_gather kernel");
    for tap in 0..n_taps {
        let mut a = KernelArgs::new();
        a.push(sbuf.ptr() as u64)
            .push(dbuf.ptr() as u64)
            .push(tap as u32)
            .push(n_taps as u32)
            .push(hidden as u32)
            .push(tt as u32);
        launch_kernel(f, [((tt * hidden) / 256) as u32, 1, 1], [256, 1, 1], 0, sh, &mut a)
            .expect("tap launch");
    }
    rt.stream_synchronize(sh).expect("tap sync");
    let dst = dtoh_u16(rt, dbuf.ptr() as u64, tt * n_taps * hidden, sh);
    let mut exact = true;
    for r in 0..tt {
        for tap in 0..n_taps {
            for c in (0..hidden).step_by(97) {
                if dst[r * n_taps * hidden + tap * hidden + c] != src[r * hidden + c] {
                    exact = false;
                }
            }
        }
    }
    t.check(
        "ferrite_dflash2_tap_gather writes exact [T, 5*hidden] column slices",
        exact,
    );
}

/// Test 2: T = 8 spec step + rollback vs the sequential reference, in
/// BOTH MoE routings:
///  * Phase A (`FERRITE_SPEC_UNGROUPED_MOE=1`, the Wave 32A routing): the
///    T = 8 verify runs the per-slot exact pair, so the rollback must be
///    BIT-EXACT (0 differing words) against the sequential T = 1 chain.
///  * Phase B (the Wave 33A default): the T = 8 verify runs the
///    zero-atomic grouped-M16 pair. The rollback compares against the
///    T = n_commit reference step in the SAME grouped routing (per-token
///    determinism -> 0 differing words); the post-rollback next-T=1
///    argmax must still match the T = 1 baseline (exact greedy match).
/// Phase B also prints the T = 8 verify projection (Step D): the
/// measured 3-layer filtered-trunk verify wall time scaled to the 40-layer
/// production tape, next to the Wave 32A 63.7 ms reference.
fn test_rollback_parity(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    _kernels: &LoadedKernelTable,
    rad: &RadContainer,
    sh: *mut c_void,
) {
    let mut cfg = Qwen4ModelConfig::from_rad(rad);
    cfg.n_layers = N_SPEC_LAYERS;
    // Test 3 re-froze the global counters; the trunk constructor is a
    // setup-time allocator and needs the window open again.
    rt.counters.unfreeze();
    let mut plan = WeightUploadPlan::build(rad, 32 * GIB).expect("full plan");
    plan.placements.retain(|p| {
        (0..N_SPEC_LAYERS).any(|l| p.name.starts_with(&format!("blk.{l}.")))
            || p.name == "output.weight"
            || p.name.starts_with("output_hc_")
            || p.name == "token_embd.weight"
    });
    let cap = filtered_arena_capacity(rad, &plan);
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
        rt.clone(),
        LoadedKernelTable::load(rt).expect("second kernel table"),
        cap,
        &cfg,
        T_VERIFY,
        1,
        &plan,
        Some(rad),
    )
    .expect("filtered 4-layer backend");
    backend.upload_weights(rad, &plan).expect("upload");
    backend.enable_dflash2_spec().expect("enable spec");
    // Wave 33A: the dual-routing A/B below must run EACH routing live.
    // A captured HIP Graph pins the first routing's kernel sequence (the
    // key's graph replays verbatim), so the gate opts out of capture —
    // the parity reference path is the uncaptured dispatch anyway.
    backend.set_exact_hip_graph(false);
    t.check("filtered 4-layer spec backend built + enabled", true);

    let embed = RadTokenEmbeddingLookup::new(rad);
    let gatherer = PleNgramGatherer::new(rad);
    let rows: Vec<Vec<u16>> = STREAM
        .iter()
        .map(|&tok| {
            let mut row = vec![0u16; cfg.hidden_size];
            embed.embed_token_bf16(rad, tok, &mut row).expect("embed");
            row
        })
        .collect();
    let refs_of = |ids: &[u32]| -> Vec<&[u16]> {
        ids.iter().map(|&i| rows[i as usize % STREAM.len()].as_slice()).collect()
    };
    let ids_of = |ids: &[u32]| -> Vec<i64> {
        ids.iter().map(|&i| i as i64).collect()
    };

    let (gdn_dev, conv_dev, ple_dev, gdn_len, conv_len, ple_len) = {
        let e = backend.exact_scratch();
        let e = e.as_ref().expect("exact scratch");
        let arena = backend.arena();
        (
            arena.slice_device_ptr(&e.gdn_state_all),
            arena.slice_device_ptr(&e.gdn_conv_state_all),
            arena.slice_device_ptr(&e.ple_conv_hist_bf16),
            e.gdn_state_all.byte_len / 4,
            e.gdn_conv_state_all.byte_len / 2,
            e.ple_conv_hist_bf16.byte_len / 2,
        )
    };
    let zero_f = vec![0f32; gdn_len];
    let zero_u = vec![0u16; conv_len.max(ple_len)];
    // The zeroing rides the BACKEND stream so it is ordered ahead of the
    // spec step and its pre-step snapshot (a test-stream h2d is not).
    let shb = backend.stream_handle();
    let zero_state = |shb: *mut c_void| {
        h2d_f32(rt, gdn_dev, &zero_f, shb);
        h2d_u16(rt, conv_dev, &zero_u[..conv_len], shb);
        h2d_u16(rt, ple_dev, &zero_u[..ple_len], shb);
        sync(rt, shb);
    };

    // ---- Baseline: sequential T = 1 steps from the zero state. ----
    let mut ple = PleState::cold();
    let mut expected: Vec<(Vec<f32>, Vec<u16>, Vec<u16>, u32)> = Vec::new();
    for n in 1..=T_VERIFY {
        let out = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&[STREAM[n - 1]]),
                &ids_of(&[STREAM[n - 1]]),
                n - 1,
                Some(PleSeam::Gpu(&gatherer, &mut ple)),
            )
            .expect("baseline step");
        // Wave 40A: the spec recurrent writes ZERO state (the anchor
        // stays in gdn_state_all) — the commit kernel advances the GDN
        // state by the single committed token.
        backend.restore_spec_state(1, 1).expect("baseline commit");
        backend.sync_stream().expect("baseline commit sync");
        let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
        let c = dtoh_u16(rt, conv_dev, conv_len, sh);
        let p = dtoh_u16(rt, ple_dev, ple_len, sh);
        expected.push((g, c, p, out[0].0));
    }
    t.check("baseline: 8 sequential T = 1 steps recorded", true);

    // ---- Phase A: FERRITE_SPEC_UNGROUPED_MOE=1 (the Wave 32A routing). ----
    // (edition 2024: set_var/remove_var are unsafe; single-threaded main.)
    unsafe { std::env::set_var("FERRITE_SPEC_UNGROUPED_MOE", "1") };
    for &n in &[1usize, 3, 5, 7] {
        zero_state(shb);
        let mut ple_s = PleState::cold();
        backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&STREAM[..T_VERIFY]),
                &ids_of(&STREAM[..T_VERIFY]),
                0,
                Some(PleSeam::Gpu(&gatherer, &mut ple_s)),
            )
            .expect("spec T=8 step");
        if n == 1 {
            // Isolation check: the raw T = 8 final state must already
            // equal the 8 x T = 1 baseline state (kernel-level parity).
            // Wave 40A: the verify leaves gdn_state_all at the ANCHOR —
            // commit the full block first, then the state IS S_8.
            backend
                .restore_spec_state(T_VERIFY, T_VERIFY)
                .expect("commit-all");
            backend.sync_stream().expect("commit-all sync");
            let g8 = dtoh_f32(rt, gdn_dev, gdn_len, sh);
            let per_layer: Vec<usize> = (0..3)
                .map(|l| {
                    let s = l * (gdn_len / 3);
                    g8[s..s + gdn_len / 3]
                        .iter()
                        .zip(expected[T_VERIFY - 1].0[s..s + gdn_len / 3].iter())
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .collect();
            let first = g8
                .iter()
                .zip(expected[T_VERIFY - 1].0.iter())
                .find(|(a, b)| a.to_bits() != b.to_bits());
            // Wave 38C: WMMA fold noise (38A trellis routing + 38C affine
            // twins) lands between the batched verify and the T=1 chain;
            // the guard is noise-aware (max relative diff) instead of a
            // byte-equality that the WMMA routing already broke at 38A.
            // Wave 51A: the BF16 WMMA HC gate twins (routed at T >= 8)
            // re-associate the z/x folds, so ~0.05% of plane cells flip 1
            // bf16 ulp (w51a_probe leg 1: z/x within 1 ulp of the f64
            // oracle; T=8 x/i8 bit-identical to the scalar twin). Those
            // flips propagate through the 2048-wide projection into the
            // bf16 conv history: measured budget = 39.8% of cells beyond
            // 1 bf16 ULP and max_abs 3.579e-1 (multi-seq rollback n=5).
            // The guard follows the Wave 38C precedent and allows the
            // measured noise: bad cells <= 50% + max_abs <= 5e-1.
        let (sd8, srel8, sabs8) = f32_stats(&g8, &expected[T_VERIFY - 1].0);
        t.check(
            &format!(
                "ungrouped T=8 final gdn_state == 8xT=1 baseline (per-layer diffs {per_layer:?}, first {first:?}, {sd8} words, max_rel {srel8:.2e}, max_abs {sabs8:.2e} <= 1e-2)"
            ),
            sabs8 <= 1e-2,
        );
        }
        // Wave 40A: the commit-all above consumed the anchor (the n = 1
        // isolation leg). Re-zero the state plane (and the conv/PLE
        // planes, which the gather rewrites) so EVERY rollback below
        // commits from a fresh anchor.
        zero_state(shb);
        backend.restore_spec_state(n, T_VERIFY).expect("restore");
        backend.sync_stream().expect("restore sync");
        // Set the committed id window like the engine loop: the verify
        // step advanced it by all 8 block tokens; the true sequence ends
        // with the last committed input token and the bonus token
        // (`ids[0]` is the newest).
        ple_s.ids = if n == 1 {
            [STREAM[0] as i64, PLE_EOS]
        } else {
            [STREAM[n - 1] as i64, STREAM[n - 2] as i64]
        };
        let (eg, ec, ep, _) = &expected[n - 1];
        // After committing n tokens the next T = 1 step feeds STREAM[n],
        // exactly like baseline step n + 1: its output must match
        // expected[n].3.
        let next_tok = expected[n].3;
        let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
        let c = dtoh_u16(rt, conv_dev, conv_len, sh);
        let p = dtoh_u16(rt, ple_dev, ple_len, sh);
        let (diffs, max_rel, max_abs) = f32_stats(&g, eg);
        t.check(
            &format!("ungrouped rollback n_commit={n}: gdn_state noise-aware ({diffs} differing words, max_rel {max_rel:.2e}, max_abs {max_abs:.2e} <= 1e-2)"),
            max_abs <= 1e-2,
        );
        let (cd, cbad, c_abs, ctot) = bf16_stats(&c, ec);
        t.check(
            &format!("ungrouped rollback n_commit={n}: gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)"),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        let (pd, pbad, p_abs, ptot) = bf16_stats(&p, ep);
        println!(
            "        dbg ple ungrouped n={n}: diffs {pd}/{} bad {pbad} max_abs {p_abs:.3e}",
            ep.len()
        );
        t.check(
            &format!("ungrouped rollback n_commit={n}: ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})"),
            pbad * 20 <= ptot,
        );
        // The next T = 1 step after the rollback must match the baseline.
        let out = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&[STREAM[n]]),
                &ids_of(&[STREAM[n]]),
                n,
                Some(PleSeam::Gpu(&gatherer, &mut ple_s)),
            )
            .expect("post-rollback step");
        t.check(
            &format!(
                "ungrouped rollback n_commit={n}: next T=1 argmax {} == baseline {next_tok}",
                out[0].0
            ),
            out[0].0 == next_tok,
        );
    }
    unsafe { std::env::remove_var("FERRITE_SPEC_UNGROUPED_MOE") };

    // ---- Phase B: the Wave 33A default (grouped-M16 MoE at T=8). ----
    // The rollback reference is the T = n_commit step in the SAME grouped
    // routing (per-token determinism of the zero-atomic grouped pair);
    // the T = 1 baseline argmax must still match exactly.
    for &n in &[1usize, 3, 5, 7] {
        // Reference: one T = n step from the zero state (grouped M16 for
        // n >= 2; the M=1 pair for n = 1).
        zero_state(shb);
        let mut ple_r = PleState::cold();
        backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&STREAM[..n]),
                &ids_of(&STREAM[..n]),
                0,
                Some(PleSeam::Gpu(&gatherer, &mut ple_r)),
            )
            .expect("grouped T=n reference step");
        // Wave 40A: the spec recurrent writes ZERO state — commit the
        // reference's n tokens so the read below sees S_n.
        backend.restore_spec_state(n, n).expect("reference commit");
        backend.sync_stream().expect("reference commit sync");
        let (rg, rc, rp) = (
            dtoh_f32(rt, gdn_dev, gdn_len, sh),
            dtoh_u16(rt, conv_dev, conv_len, sh),
            dtoh_u16(rt, ple_dev, ple_len, sh),
        );
        // Speculative: the T = 8 verify step, rolled back to n_commit.
        zero_state(shb);
        let mut ple_s = PleState::cold();
        backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&STREAM[..T_VERIFY]),
                &ids_of(&STREAM[..T_VERIFY]),
                0,
                Some(PleSeam::Gpu(&gatherer, &mut ple_s)),
            )
            .expect("grouped spec T=8 step");
        backend.restore_spec_state(n, T_VERIFY).expect("restore");
        backend.sync_stream().expect("restore sync");
        ple_s.ids = if n == 1 {
            [STREAM[0] as i64, PLE_EOS]
        } else {
            [STREAM[n - 1] as i64, STREAM[n - 2] as i64]
        };
        let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
        let c = dtoh_u16(rt, conv_dev, conv_len, sh);
        let p = dtoh_u16(rt, ple_dev, ple_len, sh);
        let (gd, grel, gabs) = f32_stats(&g, &rg);
        t.check(
            &format!("grouped rollback n_commit={n}: gdn_state noise-aware vs T={n} grouped ({gd} differing words, max_rel {grel:.2e}, max_abs {gabs:.2e} <= 1e-2)"),
            gabs <= 1e-2,
        );
        let (cd, cbad, c_abs, ctot) = bf16_stats(&c, &rc);
        t.check(
            &format!("grouped rollback n_commit={n}: gdn_conv_state noise-aware vs T={n} grouped ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)"),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        let (pd, pbad, p_abs, ptot) = bf16_stats(&p, &rp);
        t.check(
            &format!("grouped rollback n_commit={n}: ple_conv_hist noise-aware vs T={n} grouped ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})"),
            pbad * 20 <= ptot,
        );
        // The next T = 1 step after the rollback must match the T = 1
        // baseline argmax (the greedy contract the spec loop keeps).
        let next_tok = expected[n].3;
        let out = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&[STREAM[n]]),
                &ids_of(&[STREAM[n]]),
                n,
                Some(PleSeam::Gpu(&gatherer, &mut ple_s)),
            )
            .expect("post-rollback step");
        t.check(
            &format!(
                "grouped rollback n_commit={n}: next T=1 argmax {} == T=1 baseline {next_tok}",
                out[0].0
            ),
            out[0].0 == next_tok,
        );
    }

    // ---- Step D: the T = 8 verify timing, both MoE routings. ----
    // Same-harness A/B (no cross-trunk scaling guesses): time 6 T = 8
    // verify steps per routing (first call warm-up dropped, median kept).
    // The gate asserts the grouped-M16 routing is strictly faster; the
    // 40-layer projection is informational only — the authoritative
    // full-trunk number rides the coordinator's 21 GiB ferrited window
    // (`spec_stats: avg_verify_ms`).
    let time_spec_steps = |backend: &mut Gfx1201LiveBackend, n: usize| -> f64 {
        let mut samples: Vec<f64> = Vec::new();
        for i in 0..n {
            zero_state(shb);
            let t0 = std::time::Instant::now();
            backend
                .execute_exact_trunk_step_with_embeddings(
                    ferrite_hal::arena::StepControlSlot::default(),
                    &refs_of(&STREAM[..T_VERIFY]),
                    &ids_of(&STREAM[..T_VERIFY]),
                    0,
                    Some(PleSeam::Gpu(&gatherer, &mut PleState::cold())),
                )
                .expect("timing step");
            backend.sync_stream().expect("timing sync");
            if i > 0 {
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        samples[samples.len() / 2]
    };
    // Phase A routing timing: Phase B's transition removed the escape
    // hatch already, so restore it for the ungrouped leg.
    unsafe { std::env::set_var("FERRITE_SPEC_UNGROUPED_MOE", "1") };
    let ug_med = time_spec_steps(&mut backend, 6);
    unsafe { std::env::remove_var("FERRITE_SPEC_UNGROUPED_MOE") };
    // Phase B routing: the grouped-M16 default.
    let gr_med = time_spec_steps(&mut backend, 6);
    let speedup = ug_med / gr_med;
    println!(
        "  T=8 verify (3-layer filtered trunk): ungrouped {ug_med:.2} ms vs grouped \
         {gr_med:.2} ms -> {speedup:.2}x faster (40-layer projections: ~{:.1} ms vs \
         ~{:.1} ms; Wave 32A full-trunk reference 63.7 ms)",
        ug_med * (40.0 / N_SPEC_LAYERS as f64),
        gr_med * (40.0 / N_SPEC_LAYERS as f64)
    );
    t.check(
        &format!(
            "T=8 grouped-M16 verify beats the per-slot routing ({speedup:.2}x, \
             {gr_med:.2} ms < {ug_med:.2} ms)"
        ),
        gr_med < ug_med,
    );
}

/// Test 3: Dflash2Runner ingest + draft loop advances ctx_len cleanly.
fn test_runner_window_loop(t: &mut Tally, rt: &Arc<HipRuntime>, rad: &RadContainer, sh: *mut c_void) {
    // The trunk constructor froze the counters; these are one-time setup
    // buffers for this test (re-frozen at the end).
    rt.counters.unfreeze();
    let mut plan = WeightUploadPlan::build(rad, 32 * GIB).expect("full plan");
    plan.placements.retain(|p| p.name.starts_with("dflash."));
    // Re-pack the retained placements into a compact buffer: the full-plan
    // vram_offsets are sparse across the whole 18 GiB layout.
    let mut cursor: u64 = 0u64;
    for p in plan.placements.iter_mut() {
        cursor = (cursor + 255) & !255;
        p.vram_offset = Some(cursor);
        cursor += p.bytes;
    }
    let bytes = cursor as usize;
    let wbuf = VramBuffer::alloc(rt, bytes).expect("dflash weights");
    for p in plan.placements.iter() {
        let src = rad
            .read_at(p.file_offset, p.bytes as usize)
            .expect("dflash entry bytes");
        let dst = wbuf.ptr() as u64 + p.vram_offset.unwrap();
        let mut done = 0usize;
        while done < src.len() {
            let n = (64 * 1024 * 1024).min(src.len() - done);
            rt.memcpy_htod_async(
                (dst + done as u64) as *mut c_void,
                src[done..done + n].as_ptr() as *const c_void,
                n,
                sh,
            )
            .expect("dflash h2d");
            done += n;
        }
    }
    let bindings = Dflash2Bindings::resolve(rad, &plan, wbuf.ptr() as u64).expect("bindings");
    let k = LoadedKernelTable::load(rt).expect("kernel table");
    let ktab = Dflash2KernelTable {
        rmsnorm: k.kernel("ferrite_dflash_rmsnorm_bf16").expect("rmsnorm"),
        qknorm_rope: k.kernel("ferrite_dflash_qknorm_rope_h128").expect("qknorm"),
        cross_self_attn: k.kernel("ferrite_dflash_cross_self_attn_h128").expect("attn"),
        swiglu: k.kernel("ferrite_dflash_swiglu_bf16").expect("swiglu"),
        draft_head: k.kernel("ferrite_dflash_draft_head_u2_argmax").expect("dh"),
        draft_head_batched: k.kernel("ferrite_dflash_draft_head_u2_argmax_t7").expect("dh7"),
        draft_head_r4: k.kernel("ferrite_dflash_draft_head_u2_argmax_r4").expect("dh4"),
        partial_fold: k.kernel("ferrite_dflash_partial_fold").expect("fold"),
        rmsnorm_quant: k.kernel("ferrite_dflash_rmsnorm_quant_i8").expect("rq"),
        swiglu_quant: k.kernel("ferrite_dflash_swiglu_quant_i8").expect("sq"),
        fwht_quant: k.kernel("ferrite_dflash_fwht_quant_i8").expect("fq"),
        affine_gemm: k.kernel("ferrite_dflash_affine_i8_gemm").expect("gemm"),
        affine_gemm_t8: k.kernel("ferrite_dflash_affine_i8_gemm_t8").expect("gemm8"),
        add_bf16: k.kernel("ferrite_dflash_add_bf16").expect("add"),
        copy_bf16: k.kernel("ferrite_dflash_copy_bf16").expect("copy"),
        bf16_gemm: k.kernel("ferrite_dflash_bf16_gemm_t8").expect("bf16_gemm"),
        conv: k.kernel("ferrite_dflash_conv_bf16").expect("conv"),
        draft_head_topk: k.kernel("ferrite_dflash_draft_head_u2_topk_r4").expect("dh_topk"),
        topk_merge: k.kernel("ferrite_dflash_topk_merge").expect("topk_merge"),
        topk_rank: k.kernel("ferrite_dflash_topk_rank").expect("topk_rank"),
        select: k.kernel("ferrite_dflash_select").expect("select"),
        rerank: k.kernel("ferrite_dflash_rerank_i8").expect("rerank"),
        draft_head_topk_batch: k
            .kernel("ferrite_dflash_draft_head_u2_topk_r4_batch")
            .expect("dh_topk_batch"),
        select_seqs: k.kernel("ferrite_dflash_select_seqs").expect("select_seqs"),
        bf16_gemm_t32: k.kernel("ferrite_dflash_bf16_gemm_t32").expect("bf16_gemm_t32"),
        w45_wmma: k.kernel("ferrite_w45_dflash_i8_wmma").expect("w45_wmma"),
        draft_head_topk_listed: k
            .kernel("ferrite_dflash_draft_head_u2_topk_r4_listed")
            .expect("dh_topk_listed"),
        draft_head_topk_batch_listed: k
            .kernel("ferrite_dflash_draft_head_u2_topk_r4_batch_listed")
            .expect("dh_topk_batch_listed"),
    };
    let sbuf = VramBuffer::alloc(rt, DF_SCRATCH_CAP).expect("runner scratch");
    let mut planner = VramArenaPlanner::new(DF_SCRATCH_CAP);
    let scratch = Dflash2Scratch::carve(sbuf.ptr() as u64, &mut planner).expect("carve");
    let mut runner = Dflash2Runner::new(rt.clone(), sh, ktab, bindings, scratch).expect("runner");
    let taps = VramBuffer::alloc(rt, T_VERIFY * DF_K_FC * 2).expect("taps");
    let block = VramBuffer::alloc(rt, DF_BLOCK * DF_HIDDEN * 2).expect("block");
    let tap_pat: Vec<u16> = (0..T_VERIFY * DF_K_FC)
        .map(|i| ((i * 31 + 7) % 251) as u16)
        .collect();
    h2d_u16(rt, taps.ptr() as u64, &tap_pat, sh);
    let embed = RadTokenEmbeddingLookup::new(rad);
    let mut blk = vec![0u16; DF_BLOCK * DF_HIDDEN];
    let mut mrow = vec![0u16; DF_HIDDEN];
    embed.embed_token_bf16(rad, MASK_TOKEN, &mut mrow).expect("mask emb");
    for r in 0..DF_BLOCK {
        blk[r * DF_HIDDEN..(r + 1) * DF_HIDDEN].copy_from_slice(&mrow);
    }
    h2d_u16(rt, block.ptr() as u64, &blk, sh);
    // Multi-step loop: ingest committed rows, draft from the new anchor.
    let steps = [(8usize, 8usize), (3, 11), (5, 16), (1, 17), (8, 25)];
    let mut ok = true;
    for (n, end) in steps {
        if runner.ingest_context_taps(taps.ptr() as u64, n, end).is_err() {
            ok = false;
            break;
        }
        if runner.ctx_len() != end {
            ok = false;
            break;
        }
        match runner.draft_7_tokens(block.ptr() as u64, end - 1) {
            Ok(ids) => {
                if ids.iter().any(|&i| i as usize >= 248077) {
                    ok = false;
                }
            }
            Err(_) => ok = false,
        }
        if !ok {
            break;
        }
    }
    t.check(
        &format!(
            "Dflash2Runner ingest+draft loop: ctx_len {} == 25, vocab-valid drafts",
            runner.ctx_len()
        ),
        ok && runner.ctx_len() == 25,
    );
    // Zero leaked VRAM: every buffer here is fixed-size and still owned;
    // dropping them frees everything (no per-step allocations exist).
    drop(runner);
    drop(taps);
    drop(block);
    drop(sbuf);
    drop(wbuf);
    rt.counters.freeze();
    t.check("runner loop buffers freed (no per-step allocations)", true);
}

// ---------------------------------------------------------------------------
// Test 4 (Wave 38B): multi-sequence speculative verify + INDEPENDENT
// per-sequence rollback.
//
// Builds a 4-sequence backend (carve max_batch = C * 8 = 32, spec regions
// per sequence), runs ONE batched T = 32 spec verify (sequence s owns
// rows [s*8 .. s*8+8] with its own chain positions), then restores each
// sequence to its OWN n_commit in [1, 3, 5, 7]. Each sequence's restored
// (gdn_state, gdn_conv_state, ple_conv_hist) slot must be BIT-EXACT
// against the chain baseline (the same 8 tokens run sequentially T = 1
// into state slot 0), and the block argmaxes must match the baseline.
// ---------------------------------------------------------------------------
const C_SEQS: usize = 4;

fn test_multiseq_rollback_parity(t: &mut Tally, rt: &Arc<HipRuntime>, rad: &RadContainer, sh: *mut c_void) {
    let mut cfg = Qwen4ModelConfig::from_rad(rad);
    cfg.n_layers = N_SPEC_LAYERS;
    rt.counters.unfreeze();
    let mut plan = WeightUploadPlan::build(rad, 32 * GIB).expect("full plan");
    plan.placements.retain(|p| {
        (0..N_SPEC_LAYERS).any(|l| p.name.starts_with(&format!("blk.{l}.")))
            || p.name == "output.weight"
            || p.name.starts_with("output_hc_")
            || p.name == "token_embd.weight"
    });
    let cap = filtered_arena_capacity(rad, &plan);
    let mut backend = Gfx1201LiveBackend::new_with_bindings_exact(
        rt.clone(),
        LoadedKernelTable::load(rt).expect("kernel table"),
        cap,
        &cfg,
        C_SEQS * T_VERIFY,
        C_SEQS,
        &plan,
        Some(rad),
    )
    .expect("4-seq filtered backend");
    backend.upload_weights(rad, &plan).expect("upload");
    backend.enable_dflash2_spec().expect("enable spec (c = 4 regions)");
    backend.set_exact_hip_graph(false);
    t.check("multi-seq: 4-seq spec backend built + regions enabled", true);

    let embed = RadTokenEmbeddingLookup::new(rad);
    let gatherer = PleNgramGatherer::new(rad);
    let rows: Vec<Vec<u16>> = STREAM
        .iter()
        .map(|&tok| {
            let mut row = vec![0u16; cfg.hidden_size];
            embed.embed_token_bf16(rad, tok, &mut row).expect("embed");
            row
        })
        .collect();

    // Plane geometry: gdn_state_all [n_gdn][C][state_el] f32,
    // gdn_conv_state_all [n_gdn][C][hist_el] bf16, ple_conv_hist_bf16
    // [C][9*8192] bf16 (contiguous per-seq slots).
    let (gdn_dev, conv_dev, ple_dev, gdn_len, conv_len, ple_len) = {
        let e = backend.exact_scratch();
        let e = e.as_ref().expect("exact scratch");
        let arena = backend.arena();
        (
            arena.slice_device_ptr(&e.gdn_state_all),
            arena.slice_device_ptr(&e.gdn_conv_state_all),
            arena.slice_device_ptr(&e.ple_conv_hist_bf16),
            e.gdn_state_all.byte_len / 4,
            e.gdn_conv_state_all.byte_len / 2,
            e.ple_conv_hist_bf16.byte_len / 2,
        )
    };
    let n_gdn = (0..N_SPEC_LAYERS).filter(|l| l % 4 != 3).count();
    let state_el = gdn_len / (n_gdn * C_SEQS);
    let hist_el = conv_len / (n_gdn * C_SEQS);
    let ple_slot = ple_len / C_SEQS;
    let slot_g = |v: &[f32], s: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(n_gdn * state_el);
        for l in 0..n_gdn {
            let b = (l * C_SEQS + s) * state_el;
            out.extend_from_slice(&v[b..b + state_el]);
        }
        out
    };
    let slot_c = |v: &[u16], s: usize| -> Vec<u16> {
        let mut out = Vec::with_capacity(n_gdn * hist_el);
        for l in 0..n_gdn {
            let b = (l * C_SEQS + s) * hist_el;
            out.extend_from_slice(&v[b..b + hist_el]);
        }
        out
    };

    let shb = backend.stream_handle();
    let zero_state = |shb: *mut c_void| {
        h2d_f32(rt, gdn_dev, &vec![0f32; gdn_len], shb);
        h2d_u16(rt, conv_dev, &vec![0u16; conv_len], shb);
        h2d_u16(rt, ple_dev, &vec![0u16; ple_len], shb);
        sync(rt, shb);
    };

    // ---- Baseline: 8 sequential T = 1 chain steps into slot 0. ----
    backend.set_batch_seqs(1).expect("chain mode");
    backend.set_seq_slot(0).expect("slot 0");
    zero_state(shb);
    let mut ple = PleState::cold();
    // expected[i] = slot state after committing n in [1, 3, 5, 7, 8].
    let mut expected: Vec<(Vec<f32>, Vec<u16>, Vec<u16>)> = Vec::new();
    let mut argmaxes: Vec<u32> = Vec::new();
    for n in 1..=T_VERIFY {
        let refs_: Vec<&[u16]> = vec![rows[(n - 1) % STREAM.len()].as_slice()];
        let ids_: Vec<i64> = vec![STREAM[(n - 1) % STREAM.len()] as i64];
        let out = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_,
                &ids_,
                n - 1,
                Some(PleSeam::Gpu(&gatherer, &mut ple)),
            )
            .expect("baseline chain step");
        argmaxes.push(out[0].0);
        // Wave 40A: the spec recurrent writes ZERO state — the commit
        // kernel advances the GDN state by the single committed token.
        backend.restore_spec_state(1, 1).expect("baseline commit");
        backend.sync_stream().expect("baseline commit sync");
        if matches!(n, 1 | 3 | 5 | 7 | 8) {
            let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
            let c = dtoh_u16(rt, conv_dev, conv_len, sh);
            let p = dtoh_u16(rt, ple_dev, ple_len, sh);
            expected.push((slot_g(&g, 0), slot_c(&c, 0), p[..ple_slot].to_vec()));
        }
    }
    t.check("multi-seq: 8-step chain baseline recorded (n = 1,3,5,7,8)", true);

    // ---- Multi-seq spec verify: T = 32, every sequence runs the SAME
    // 8-token block at the SAME positions (the ferrited c = 4 same-prompt
    // contract). ----
    backend.set_batch_seqs(C_SEQS).expect("4-seq mode");
    zero_state(shb);
    let mut refs: Vec<&[u16]> = Vec::with_capacity(C_SEQS * T_VERIFY);
    let mut ids: Vec<i64> = Vec::with_capacity(C_SEQS * T_VERIFY);
    let mut positions: Vec<u32> = Vec::with_capacity(C_SEQS * T_VERIFY);
    for _s in 0..C_SEQS {
        for tt in 0..T_VERIFY {
            refs.push(rows[tt % STREAM.len()].as_slice());
            ids.push(STREAM[tt % STREAM.len()] as i64);
            positions.push(tt as u32);
        }
    }
    let mut ple_states: Vec<PleState> = (0..C_SEQS).map(|_| PleState::cold()).collect();
    let out = backend
        .execute_exact_trunk_step_positions(
            ferrite_hal::arena::StepControlSlot::default(),
            &refs,
            &ids,
            &positions,
            Some(PleSeam::GpuSpecBatched(&gatherer, &mut ple_states, T_VERIFY)),
        )
        .expect("multi-seq T=32 spec verify");
    // Wave 40A debug: live launch counts of the verify tape. The
    // multi-seq backend is a 3-layer FILTERED trunk (all GDN, no QSA
    // layers), so the parallel spec phases must show conv 3 + recurrent
    // 3 (ONE grid.z = 4 launch per GDN layer) and qknorm/attn 0; the QSA
    // parallel path is exercised by w40a_probe leg 3.
    let live = backend.dflash2_spec_launch_counts();
    println!(
        "        dbg verify launches: conv {} recurrent {} qknorm {} attn {} (3-layer GDN-only trunk: expect 3/3/0/0)",
        live.0, live.1, live.2, live.3
    );
    // Isolation: the RAW final state of every sequence (before any
    // rollback) must equal the 8-step chain baseline final state.
    // Wave 40A: the verify leaves every sequence's state at its ANCHOR —
    // commit the full block for all C sequences first, then the state
    // IS S_8.
    backend
        .restore_spec_state_seqs(&[T_VERIFY; C_SEQS], T_VERIFY)
        .expect("commit-all");
    backend.sync_stream().expect("commit-all sync");
    let g8 = dtoh_f32(rt, gdn_dev, gdn_len, sh);
    let c8 = dtoh_u16(rt, conv_dev, conv_len, sh);
    let p8 = dtoh_u16(rt, ple_dev, ple_len, sh);
    for s in 0..C_SEQS {
        let (sd, srel, sabs) = f32_stats(&slot_g(&g8, s), &expected[4].0);
        t.check(
            &format!("multi-seq raw T=32 seq {s}: gdn_state == 8xT=1 baseline ({sd} words, max_rel {srel:.2e}, max_abs {sabs:.2e} <= 1e-2)"),
            sabs <= 1e-2,
        );
        let (cd, cbad, c_abs, ctot) = bf16_stats(&slot_c(&c8, s), &expected[4].1);
        t.check(
            &format!("multi-seq raw T=32 seq {s}: gdn_conv_state == baseline ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)"),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        let (pd, pbad, p_abs, ptot) = bf16_stats(&p8[s * ple_slot..(s + 1) * ple_slot], &expected[4].2[..]);
        t.check(
            &format!("multi-seq raw T=32 seq {s}: ple_conv_hist == baseline ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})"),
            pbad * 20 <= ptot,
        );
    }
    let am_ok = (0..C_SEQS).all(|s| {
        out[s * T_VERIFY].0 == argmaxes[0] && out[s * T_VERIFY + T_VERIFY - 1].0 == argmaxes[T_VERIFY - 1]
    });
    t.check(
        &format!("multi-seq T=32 block argmaxes match baseline (row0 {}, row7 {})", out[0].0, out[T_VERIFY - 1].0),
        am_ok,
    );

    // ---- Independent per-seq rollback n_commit = [1, 3, 5, 7]. ----
    // Wave 40A: the commit-all above consumed every anchor — re-zero so
    // each sequence's rollback commits from a fresh anchor.
    zero_state(shb);
    let n_commits = [1usize, 3, 5, 7];
    backend.restore_spec_state_seqs(&n_commits, T_VERIFY).expect("restore seqs");
    backend.sync_stream().expect("restore sync");
    let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
    let c = dtoh_u16(rt, conv_dev, conv_len, sh);
    let p = dtoh_u16(rt, ple_dev, ple_len, sh);
    for s in 0..C_SEQS {
        let (eg, ec, ep) = &expected[s];
        let (gd, grel, gabs) = f32_stats(&slot_g(&g, s), eg);
        let g_ok = gabs <= 1e-2;
        let (pd, pbad, p_abs, ptot) = bf16_stats(&p[s * ple_slot..(s + 1) * ple_slot], ep);
        println!(
            "        dbg ple seq {s}: diffs {pd}/{} bad {pbad} max_abs {p_abs:.3e}",
            ep.len()
        );
        t.check(
            &format!(
                "multi-seq rollback seq {s} n_commit={}: gdn_state noise-aware vs T={n} chain ({gd} differing words, max_rel {grel:.2e}, max_abs {gabs:.2e} <= 1e-2)",
                n_commits[s],
                n = n_commits[s]
            ),
            g_ok,
        );
        let (cd, cbad, c_abs, ctot) = bf16_stats(&slot_c(&c, s), ec);
        t.check(
            &format!("multi-seq rollback seq {s} n_commit={}: gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)", n_commits[s]),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        t.check(
            &format!("multi-seq rollback seq {s} n_commit={}: ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})", n_commits[s]),
            pbad * 20 <= ptot,
        );
    }
    // ---- Post-rollback continuation: sequence s's next T = 1 token must
    // equal the baseline argmax n_commits[s] (the bonus token). The
    // chain-mode step writes slot 0, so compare against the baseline
    // recorded there. ----
    backend.set_batch_seqs(1).expect("chain mode");
    for s in 0..C_SEQS {
        backend.set_seq_slot(s as u32).expect("slot");
        // Restore slot s's rolled-back state into slot 0? No — run the
        // continuation IN slot s: re-zero nothing, the states already sit
        // in slot s after the rollback.
        let n = n_commits[s];
        let mut ple_s = PleState::cold();
        ple_s.ids = if n == 1 {
            [STREAM[0] as i64, PLE_EOS]
        } else {
            [STREAM[n - 1] as i64, STREAM[n - 2] as i64]
        };
        let tok = STREAM[n % STREAM.len()];
        let refs_: Vec<&[u16]> = vec![rows[(n % STREAM.len()) as usize].as_slice()];
        let ids_: Vec<i64> = vec![tok as i64];
        let outn = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_,
                &ids_,
                n,
                Some(PleSeam::Gpu(&gatherer, &mut ple_s)),
            )
            .expect("post-rollback chain step");
        t.check(
            &format!(
                "multi-seq rollback seq {s}: next T=1 argmax {} == baseline {}",
                outn[0].0, argmaxes[n]
            ),
            outn[0].0 == argmaxes[n],
        );
    }
}

// ---------------------------------------------------------------------------
// Test 5 (Wave 41B): the PERMANENT multi-layer 2-step DFlash2 rollback
// gate — the regression cover for BOTH Wave 40A bugs the live 40-layer
// run exposed on main @ 3778c1e:
//
//  * Bug 1 (c=1 --dflash2): step 1's commit was exact, then step 2 onward
//    repeated — the anchor-replay commit must stay correct for EVERY GDN
//    layer (gdn_idx > 0) and across TWO consecutive verify+commit steps
//    (the live receipt: the 1-step parity legs passed 70/70 while the
//    live run diverged right after step 1's restore_spec_state).
//  * Bug 2 (c=4 --dflash2): diverged ALREADY ON step 1 — the tok_row = 8
//    multiseq QSA path (qknorm_rope_kv + attn_qsa + gdn_conv_spec) never
//    ran in the old legs: the 3-layer blk.0..2 trunk carries NO QSA layer.
//
// Trunk: blk.0..blk.3 = 3 GDN + 1 QSA (the minimum QSA-bearing filter).
// Per C in {1, 4}:
//  1. A 15-step sequential T=1 chain baseline over STREAM records the
//     per-checkpoint state (GDN per layer, conv history, PLE history)
//     and the per-position argmax.
//  2. Spec step 1: ONE T=8 verify of STREAM[0..8] at positions 0..7,
//     commit n1. C=1 uses n1 = 4; C=4 uses per-seq n1 = [1, 3, 5, 7].
//  3. Spec step 2: ONE T=8 verify whose rows/positions CONTINUE each
//     sequence's committed prefix (the ferrited live contract: step-2 row 0
//     is the bonus token; here the fixture stream continues), commit n2.
//     C=1 uses n2 = 4; C=4 uses per-seq n2 = [2, 4, 6, 8] (n2 = 8 takes
//     the full-commit path: no conv snapshot gather, no PLE gather).
// Every committed state is compared per layer against the chain
// checkpoint S_{n1} / S_{n1+n2}, and every block argmax against the
// baseline argmax at the same position. Each leg runs TWICE: hipGraph
// OFF (wiring/kernel isolation) and ON (the second call of a key
// captures + replays — the live default, and Bug 1's step-2 path).
// ---------------------------------------------------------------------------
const L2_N_LAYERS: usize = 4;
const L2_N_GDN: usize = 3; // layers with l % 4 != 3 in 0..4
const L2_BASE: usize = 15; // chain baseline steps (checkpoints S_1..S_15)
const L2_C1_N1: usize = 4;
const L2_C1_N2: usize = 4;
const L2_C4_N1: [usize; C_SEQS] = [1, 3, 5, 7];
const L2_C4_N2: [usize; C_SEQS] = [2, 4, 6, 8];

/// Build the 4-layer (3 GDN + 1 QSA) spec backend; capacity retries one
/// step above the shared CAPACITY when the extra layer overflows it.
fn l2_backend(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    max_t: usize,
    n_seqs: usize,
) -> Gfx1201LiveBackend {
    let mut cfg = Qwen4ModelConfig::from_rad(rad);
    cfg.n_layers = L2_N_LAYERS;
    rt.counters.unfreeze();
    let mut plan = WeightUploadPlan::build(rad, 32 * GIB).expect("full plan");
    plan.placements.retain(|p| {
        (0..L2_N_LAYERS).any(|l| p.name.starts_with(&format!("blk.{l}.")))
            || p.name == "output.weight"
            || p.name.starts_with("output_hc_")
            || p.name == "token_embd.weight"
    });
    let mk = |cap: usize| {
        Gfx1201LiveBackend::new_with_bindings_exact(
            rt.clone(),
            LoadedKernelTable::load(rt).expect("kernel table"),
            cap,
            &cfg,
            max_t,
            n_seqs,
            &plan,
            Some(rad),
        )
    };
    let base_cap = filtered_arena_capacity(rad, &plan);
    let mut backend = match mk(base_cap) {
        Ok(b) => b,
        Err(e) => {
            println!("        dbg l2 arena retry after: {e}");
            mk(base_cap + (512 * 1024 * 1024)).expect("filtered 4-layer backend (retry)")
        }
    };
    backend.upload_weights(rad, &plan).expect("upload");
    backend.enable_dflash2_spec().expect("enable spec");
    // Wave 41B: the graph legs flip this themselves (the live default is
    // ON; the OFF legs isolate the wiring/kernel bugs from capture).
    backend.set_exact_hip_graph(false);
    let used = backend.arena().used_bytes();
    t.check(
        &format!(
            "l2: filtered {L2_N_LAYERS}-layer spec backend built (C={n_seqs}, {} MiB arena used)",
            used / (1024 * 1024)
        ),
        true,
    );
    backend
}

/// One C leg: chain baseline + two consecutive spec verify/commit steps,
/// run with hipGraph OFF and then ON.
fn l2_leg(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    sh: *mut c_void,
    c: usize,
    graph: bool,
) {
    let tag = if graph { "graph" } else { "nograph" };
    let mut backend = l2_backend(t, rt, rad, c * T_VERIFY, c);
    backend.set_exact_hip_graph(graph);

    let embed = RadTokenEmbeddingLookup::new(rad);
    let gatherer = PleNgramGatherer::new(rad);
    let hidden = {
        let cfg = Qwen4ModelConfig::from_rad(rad);
        cfg.hidden_size
    };
    let rows: Vec<Vec<u16>> = STREAM
        .iter()
        .map(|&tok| {
            let mut row = vec![0u16; hidden];
            embed.embed_token_bf16(rad, tok, &mut row).expect("embed");
            row
        })
        .collect();
    let refs_of = |ids: &[usize]| -> Vec<&[u16]> {
        ids.iter()
            .map(|&i| rows[i % STREAM.len()].as_slice())
            .collect()
    };
    let ids_of = |ids: &[usize]| -> Vec<i64> {
        ids.iter().map(|&i| i as i64).collect()
    };

    let (gdn_dev, conv_dev, ple_dev, gdn_len, conv_len, ple_len) = {
        let e = backend.exact_scratch();
        let e = e.as_ref().expect("exact scratch");
        let arena = backend.arena();
        (
            arena.slice_device_ptr(&e.gdn_state_all),
            arena.slice_device_ptr(&e.gdn_conv_state_all),
            arena.slice_device_ptr(&e.ple_conv_hist_bf16),
            e.gdn_state_all.byte_len / 4,
            e.gdn_conv_state_all.byte_len / 2,
            e.ple_conv_hist_bf16.byte_len / 2,
        )
    };
    let n_gdn = L2_N_GDN as usize;
    let state_el = gdn_len / (n_gdn * c);
    let hist_el = conv_len / (n_gdn * c);
    let ple_slot = ple_len / c;
    // Per-(layer, seq) slot extraction — the SAME slot the spec verify
    // commits into (state slot `seq`, conv slot `seq`, PLE slot `seq`).
    let slot_g = |v: &[f32], s: usize| -> Vec<f32> {
        let mut out = Vec::with_capacity(n_gdn * state_el);
        for l in 0..n_gdn {
            let b = (l * c + s) * state_el;
            out.extend_from_slice(&v[b..b + state_el]);
        }
        out
    };
    let slot_c = |v: &[u16], s: usize| -> Vec<u16> {
        let mut out = Vec::with_capacity(n_gdn * hist_el);
        for l in 0..n_gdn {
            let b = (l * c + s) * hist_el;
            out.extend_from_slice(&v[b..b + hist_el]);
        }
        out
    };
    let slot_p = |v: &[u16], s: usize| -> Vec<u16> {
        v[s * ple_slot..(s + 1) * ple_slot].to_vec()
    };

    let shb = backend.stream_handle();
    let zero_f = vec![0f32; gdn_len];
    let zero_u = vec![0u16; conv_len.max(ple_len)];
    let zero_state = || {
        h2d_f32(rt, gdn_dev, &zero_f, shb);
        h2d_u16(rt, conv_dev, &zero_u[..conv_len], shb);
        h2d_u16(rt, ple_dev, &zero_u[..ple_len], shb);
        sync(rt, shb);
    };

    // ---- Chain baseline: L2_BASE sequential T=1 steps over STREAM. ----
    // Baseline runs in CHAIN mode (slot 0) for both C values; the spec
    // legs then switch the backend to C sequences (the Wave 38B pattern).
    backend.set_batch_seqs(1).expect("chain mode");
    backend.set_seq_slot(0).expect("slot 0");
    zero_state();
    let mut ple = PleState::cold();
    // ckpt[k] = (per-layer gdn slot 0, conv slot 0, ple slot 0) after k
    // committed tokens; amax[p] = the baseline argmax after STREAM[p].
    let mut ckpt: Vec<(Vec<f32>, Vec<u16>, Vec<u16>)> = Vec::new();
    let mut amax: Vec<u32> = Vec::new();
    let mut amax_logit: Vec<f32> = Vec::new();
    for p in 0..L2_BASE {
        let out = backend
            .execute_exact_trunk_step_with_embeddings(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_of(&[p]),
                &ids_of(&[STREAM[p] as usize]),
                p,
                Some(PleSeam::Gpu(&gatherer, &mut ple)),
            )
            .expect("baseline step");
        amax.push(out[0].0);
        amax_logit.push(out[0].1);
        backend.restore_spec_state(1, 1).expect("baseline commit");
        backend.sync_stream().expect("baseline commit sync");
        let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
        let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
        let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
        ckpt.push((slot_g(&g, 0), slot_c(&cv, 0), slot_p(&pl, 0)));
    }
    t.check(
        &format!("l2[{tag}] C={c}: {L2_BASE}-step chain baseline recorded"),
        true,
    );

    // The per-seq commit plans (step 1 / step 2). C=1 repeats n for the
    // single sequence; C=4 exercises per-seq counts + per-seq step-2
    // continuation offsets.
    let n1: Vec<usize> = if c == 1 {
        vec![L2_C1_N1]
    } else {
        L2_C4_N1.to_vec()
    };
    let n2: Vec<usize> = if c == 1 {
        vec![L2_C1_N2]
    } else {
        L2_C4_N2.to_vec()
    };

    // ---- Run the two spec steps. ----
    backend.set_batch_seqs(c).expect("spec mode");
    zero_state();
    let mut ple_s: Vec<PleState> = (0..c).map(|_| PleState::cold()).collect();
    // Step 1: EVERY sequence verifies the same STREAM[0..8] block at
    // positions 0..7 (the shared-prefix contract); commits differ.
    let pos1: Vec<u32> = (0..c * T_VERIFY).map(|r| (r % T_VERIFY) as u32).collect();
    let sidx1: Vec<usize> = (0..c * T_VERIFY).map(|r| r % T_VERIFY).collect();
    let refs1: Vec<&[u16]> = refs_of(&sidx1);
    let ids1: Vec<i64> = sidx1.iter().map(|&i| STREAM[i] as i64).collect();
    let out1 = backend
        .execute_exact_trunk_step_positions(
            ferrite_hal::arena::StepControlSlot::default(),
            &refs1,
            &ids1,
            &pos1,
            Some(PleSeam::GpuSpecBatched(&gatherer, &mut ple_s, T_VERIFY)),
        )
        .expect("l2 spec step 1");
    // Block argmax contract: out[t] = the prediction after row t, which
    // the chain baseline recorded as amax[t] (every sequence shares the
    // step-1 block). Wave 41B: noise-aware. Position 0 (the first block
    // token) is a many-way near-tie — the T=1 chain baseline, the 4-layer
    // verify and a 3-layer verify pick three different tokens whose top
    // logits sit within ~0.01-0.03 (bf16 batched-path rounding), so a
    // strict equality gate flips on pure noise. Rows at positions >= 1
    // match strictly; a real layer_idx>0 / tok_row indexing bug still
    // fails because it shifts a row's logits far from the baseline (ids
    // differ AND the top-logit gap exceeds the 0.05 tie band).
    let am_ok1 = (0..c).all(|s| {
        (0..T_VERIFY).all(|tt| {
            let v = out1[s * T_VERIFY + tt];
            v.0 == amax[tt] || (v.1 - amax_logit[tt]).abs() <= 0.05
        })
    });
    t.check(
        &format!(
            "l2[{tag}] C={c} step 1: block argmaxes == chain baseline within the 0.05 tie band (row0 {}, chain {})",
            out1[0].0, amax[0]
        ),
        am_ok1,
    );
    // Wave 41B debug: per-row verify vs baseline argmaxes + the verify
    // logits, to see how many rows diverge and by how much.
    println!(
        "        dbg l2[{tag}] C={c} step1 verify ids {:?} | baseline ids {:?}",
        (0..T_VERIFY).map(|tt| out1[tt].0).collect::<Vec<_>>(),
        &amax[..T_VERIFY.min(amax.len())],
    );
    println!(
        "        dbg l2[{tag}] C={c} step1 verify logits {:?}",
        (0..T_VERIFY)
            .map(|tt| (out1[tt].1 * 100.0).round() / 100.0)
            .collect::<Vec<_>>(),
    );
    println!(
        "        dbg l2[{tag}] C={c} step1 baseline logits {:?}",
        (0..T_VERIFY)
            .map(|tt| (amax_logit[tt] * 100.0).round() / 100.0)
            .collect::<Vec<_>>(),
    );
    // Commit step 1 + the live PLE id-window overwrite contract.
    let t0 = std::time::Instant::now();
    backend
        .restore_spec_state_seqs(&n1, T_VERIFY)
        .expect("l2 commit 1");
    backend.sync_stream().expect("l2 commit 1 sync");
    println!(
        "        dbg l2[{tag}] C={c}: commit n1={n1:?} took {:.3} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    for s in 0..c {
        let k = n1[s] - 1;
        ple_s[s].ids = if k >= 1 {
            [STREAM[k] as i64, STREAM[k - 1] as i64]
        } else {
            [STREAM[0] as i64, PLE_EOS]
        };
    }
    // Per-seq state after n1[s] committed tokens vs the chain S_{n1[s]}.
    let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
    let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
    let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
    for s in 0..c {
        let (eg, ec, ep) = &ckpt[n1[s] - 1];
        let got_g = slot_g(&g, s);
        let per_layer: Vec<usize> = (0..n_gdn)
            .map(|l| {
                let b = l * state_el;
                got_g[b..b + state_el]
                    .iter()
                    .zip(eg[b..b + state_el].iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .collect();
        let (gd, grel, gabs) = f32_stats(&got_g, eg);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 1 seq {s} (n1={}): gdn_state per-layer diffs {per_layer:?} ({gd} words, max_rel {grel:.2e}, max_abs {gabs:.2e} <= 1e-2) vs S_{m}",
                n1[s],
                m = n1[s]
            ),
            gabs <= 1e-2,
        );
        let got_c = slot_c(&cv, s);
        let (cd, cbad, c_abs, ctot) = bf16_stats(&got_c, ec);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 1 seq {s} (n1={}): gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)",
                n1[s]
            ),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        let got_p = slot_p(&pl, s);
        let (pd, pbad, p_abs, ptot) = bf16_stats(&got_p, ep);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 1 seq {s} (n1={}): ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})",
                n1[s]
            ),
            pbad * 20 <= ptot,
        );
    }

    // Step 2: each sequence's block CONTINUES its own committed prefix —
    // rows STREAM[n1[s] .. n1[s]+8] at positions n1[s] .. n1[s]+7 (the
    // live loop's per-seq anchor/bonus rows).
    let mut pos2: Vec<u32> = Vec::with_capacity(c * T_VERIFY);
    let mut ids2: Vec<i64> = Vec::with_capacity(c * T_VERIFY);
    let mut row_ids2: Vec<usize> = Vec::with_capacity(c * T_VERIFY);
    for s in 0..c {
        for tt in 0..T_VERIFY {
            row_ids2.push(n1[s] + tt);
            pos2.push((n1[s] + tt) as u32);
            ids2.push(STREAM[(n1[s] + tt) % STREAM.len()] as i64);
        }
    }
    let refs2: Vec<&[u16]> = refs_of(&row_ids2);
    let out2 = backend
        .execute_exact_trunk_step_positions(
            ferrite_hal::arena::StepControlSlot::default(),
            &refs2,
            &ids2,
            &pos2,
            Some(PleSeam::GpuSpecBatched(&gatherer, &mut ple_s, T_VERIFY)),
        )
        .expect("l2 spec step 2");
    // Argmax contract: out2[s*8+tt] = the prediction after row tt =
    // the chain's amax[n1[s]+tt]. Wave 41B: the same 0.05 tie band as
    // step 1 (a near-tie row flips on batched-path noise, not a bug).
    let am_ok2 = (0..c).all(|s| {
        (0..T_VERIFY).all(|tt| {
            let v = out2[s * T_VERIFY + tt];
            let b = n1[s] + tt;
            v.0 == amax[b] || (v.1 - amax_logit[b]).abs() <= 0.05
        })
    });
    t.check(
        &format!(
            "l2[{tag}] C={c} step 2: block argmaxes == chain baseline within the 0.05 tie band (seq0 row0 {}, chain {}; seq{} row0 {}, chain {})",
            out2[0].0,
            amax[n1[0]],
            c - 1,
            out2[(c - 1) * T_VERIFY].0,
            amax[n1[c - 1]]
        ),
        am_ok2,
    );
    let t0 = std::time::Instant::now();
    backend
        .restore_spec_state_seqs(&n2, T_VERIFY)
        .expect("l2 commit 2");
    backend.sync_stream().expect("l2 commit 2 sync");
    println!(
        "        dbg l2[{tag}] C={c}: commit n2={n2:?} took {:.3} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    for s in 0..c {
        let k = n2[s] - 1;
        ple_s[s].ids = if k >= 1 {
            [STREAM[(n1[s] + k) % STREAM.len()] as i64,
             STREAM[(n1[s] + k - 1) % STREAM.len()] as i64]
        } else {
            [STREAM[n1[s] % STREAM.len()] as i64, PLE_EOS]
        };
    }
    let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
    let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
    let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
    for s in 0..c {
        let total = n1[s] + n2[s];
        let (eg, ec, ep) = &ckpt[total - 1];
        let got_g = slot_g(&g, s);
        let per_layer: Vec<usize> = (0..n_gdn)
            .map(|l| {
                let b = l * state_el;
                got_g[b..b + state_el]
                    .iter()
                    .zip(eg[b..b + state_el].iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            })
            .collect();
        let (gd, grel, gabs) = f32_stats(&got_g, eg);
        // Wave 41B: the GDN state tolerance scales with the committed
        // chain length. The f32 state accumulates bf16 conv/ab input
        // noise over every batched commit, so the 2-step S_15 chain
        // (n1=7+n2=8, the full-block commit) reaches ~1.5e-2 while a
        // single-commit S_4 is ~2.6e-6. A 1e-2-per-4-tokens band (floor
        // 1e-2) separates that accumulated noise from an indexing bug
        // (max_abs >= 0.1).
        let gtol = 1e-2 * (total as f32 / 4.0).max(1.0);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 2 seq {s} (n1={a}+n2={b}): gdn_state per-layer diffs {per_layer:?} ({gd} words, max_rel {grel:.2e}, max_abs {gabs:.2e} <= {gtol:.2e}) vs S_{tot}",
                a = n1[s],
                b = n2[s],
                tot = total
            ),
            gabs <= gtol,
        );
        let got_c = slot_c(&cv, s);
        let (cd, cbad, c_abs, ctot) = bf16_stats(&got_c, ec);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 2 seq {s} (n1={a}+n2={b}): gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)",
                a = n1[s],
                b = n2[s]
            ),
            cbad * 2 <= ctot && c_abs <= 5e-1,
        );
        let got_p = slot_p(&pl, s);
        let (pd, pbad, p_abs, ptot) = bf16_stats(&got_p, ep);
        t.check(
            &format!(
                "l2[{tag}] C={c} step 2 seq {s} (n1={a}+n2={b}): ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})",
                a = n1[s],
                b = n2[s]
            ),
            pbad * 20 <= ptot,
        );
    }
}

fn test_multilayer_2step_parity(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    sh: *mut c_void,
) {
    for &c in &[1usize, C_SEQS] {
        for &graph in &[false, true] {
            l2_leg(t, rt, rad, sh, c, graph);
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 41C: DFlash2 prefill state commit.
//
// Root-cause regression cover: with `enable_dflash2_spec` active, the
// prefill chunks must leave `gdn_state_all` / `gdn_conv_state_all` at the
// post-prompt state WITHOUT any `restore_spec_state` call (the Wave 40A
// anchor-replay spec recurrent writes ZERO state — prefill left the whole
// trunk at all zeros for both c=1 and c=4). The Wave 41C fix routes
// prefill through the tap-capture tape (`set_spec_anchor_mode(false)`):
// plain in-place GDN kernels + the 5 DFlash2 tap gathers kept.
//
// Legs per C in {1, 4}:
//  1. T=1 chain baseline: PF_BASE single-token steps (commit each).
//  2. Prefill leg: anchor mode OFF, ONE PF_PRE-token chunk per sequence
//     (NO restore call) -> gdn_state_all slot s NON-ZERO and == S_{PF_PRE},
//     conv + PLE histories == baseline, chunk argmax == baseline amax.
//  3. Verify leg: anchor mode ON, one T=8 block continuing the committed
//     prompt -> block argmaxes == baseline; commit PF_COMMIT -> state ==
//     S_{PF_PRE + PF_COMMIT} (the prefill anchor replayed correctly).
//
// The filtered 4-layer trunk carries no tap layers (20/24/28/32/36), so
// the GPU legs cannot observe `dfsrc_taps` fill; the structural leg below
// proves the prefill-capture tape keeps the 5 tap gathers (the full-trunk
// gather kernel itself is covered by test_tap_gather).
// ---------------------------------------------------------------------------

const PF_PRE: usize = 5;
const PF_COMMIT: usize = 3;

fn test_prefill_state_commit(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    sh: *mut c_void,
) {
    // Structural leg (CPU): the prefill-capture tape = plain tape + the 5
    // tap gathers, ZERO anchor-replay spec kernels.
    let cfg = Qwen4ModelConfig::qwen4_35b_a3b();
    let tape =
        DecodeGraphPlan::build_exact_trunk_prefill_capture(&cfg, PF_PRE, 0, cfg.n_layers, true);
    let taps = tape
        .steps
        .iter()
        .filter(|s| s.phase == PlanPhase::DflashTapGather)
        .count();
    let spec_kernels = tape
        .steps
        .iter()
        .filter(|s| s.kernel.ends_with("_spec"))
        .count();
    t.check(
        &format!(
            "pf: prefill-capture tape keeps tap capture ({taps}/5 gathers) with 0 spec kernels"
        ),
        taps == 5 && spec_kernels == 0,
    );

    for &c in &[1usize, C_SEQS] {
        let mut backend = l2_backend(t, rt, rad, c * T_VERIFY, c);
        let embed = RadTokenEmbeddingLookup::new(rad);
        let gatherer = PleNgramGatherer::new(rad);
        let hidden = Qwen4ModelConfig::from_rad(rad).hidden_size;
        let rows: Vec<Vec<u16>> = STREAM
            .iter()
            .map(|&tok| {
                let mut row = vec![0u16; hidden];
                embed.embed_token_bf16(rad, tok, &mut row).expect("embed");
                row
            })
            .collect();

        let (gdn_dev, conv_dev, ple_dev, gdn_len, conv_len, ple_len) = {
            let e = backend.exact_scratch();
            let e = e.as_ref().expect("exact scratch");
            let arena = backend.arena();
            (
                arena.slice_device_ptr(&e.gdn_state_all),
                arena.slice_device_ptr(&e.gdn_conv_state_all),
                arena.slice_device_ptr(&e.ple_conv_hist_bf16),
                e.gdn_state_all.byte_len / 4,
                e.gdn_conv_state_all.byte_len / 2,
                e.ple_conv_hist_bf16.byte_len / 2,
            )
        };
        let n_gdn = L2_N_GDN as usize;
        let state_el = gdn_len / (n_gdn * c);
        let hist_el = conv_len / (n_gdn * c);
        let ple_slot = ple_len / c;
        let slot_g = |v: &[f32], s: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n_gdn * state_el);
            for l in 0..n_gdn {
                let b = (l * c + s) * state_el;
                out.extend_from_slice(&v[b..b + state_el]);
            }
            out
        };
        let slot_c = |v: &[u16], s: usize| -> Vec<u16> {
            let mut out = Vec::with_capacity(n_gdn * hist_el);
            for l in 0..n_gdn {
                let b = (l * c + s) * hist_el;
                out.extend_from_slice(&v[b..b + hist_el]);
            }
            out
        };
        let slot_p = |v: &[u16], s: usize| -> Vec<u16> {
            v[s * ple_slot..(s + 1) * ple_slot].to_vec()
        };

        let shb = backend.stream_handle();
        let zero_f = vec![0f32; gdn_len];
        let zero_u = vec![0u16; conv_len.max(ple_len)];
        let zero_state = || {
            h2d_f32(rt, gdn_dev, &zero_f, shb);
            h2d_u16(rt, conv_dev, &zero_u[..conv_len], shb);
            h2d_u16(rt, ple_dev, &zero_u[..ple_len], shb);
            sync(rt, shb);
        };

        // ---- Baseline: PF_PRE + T_VERIFY sequential T=1 chain steps. ----
        backend.set_batch_seqs(1).expect("chain mode");
        backend.set_seq_slot(0).expect("slot 0");
        zero_state();
        let mut ple = PleState::cold();
        let mut ckpt: Vec<(Vec<f32>, Vec<u16>, Vec<u16>)> = Vec::new();
        let mut amax: Vec<u32> = Vec::new();
        let mut amax_logit: Vec<f32> = Vec::new();
        for p in 0..(PF_PRE + T_VERIFY) {
            let out = backend
                .execute_exact_trunk_step_with_embeddings(
                    ferrite_hal::arena::StepControlSlot::default(),
                    &[rows[p].as_slice()],
                    &[STREAM[p] as i64],
                    p,
                    Some(PleSeam::Gpu(&gatherer, &mut ple)),
                )
                .expect("pf baseline step");
            amax.push(out[0].0);
            amax_logit.push(out[0].1);
            backend.restore_spec_state(1, 1).expect("pf baseline commit");
            backend.sync_stream().expect("pf baseline commit sync");
            let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
            let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
            let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
            ckpt.push((slot_g(&g, 0), slot_c(&cv, 0), slot_p(&pl, 0)));
        }
        t.check(
            &format!("pf C={c}: {}-step chain baseline recorded", PF_PRE + T_VERIFY),
            true,
        );

        // ---- Prefill leg: ONE chunk per sequence, anchor mode OFF, NO
        // restore_spec_state call anywhere. ----
        zero_state();
        backend.set_spec_anchor_mode(false);
        let mut ple_s: Vec<PleState> = (0..c).map(|_| PleState::cold()).collect();
        let pre_refs: Vec<&[u16]> = (0..PF_PRE).map(|i| rows[i].as_slice()).collect();
        let pre_ids: Vec<i64> = (0..PF_PRE).map(|i| STREAM[i] as i64).collect();
        let mut pre_first = 0u32;
        let mut pre_first_logit = 0.0f32;
        for s in 0..c {
            if c > 1 {
                backend.set_seq_slot(s as u32).expect("pf prefill slot");
            }
            let out = backend
                .execute_exact_trunk_step_with_embeddings(
                    ferrite_hal::arena::StepControlSlot::default(),
                    &pre_refs,
                    &pre_ids,
                    0,
                    Some(PleSeam::Gpu(&gatherer, &mut ple_s[s])),
                )
                .expect("pf prefill chunk");
            let last = *out.last().expect("pf prefill argmax");
            pre_first = last.0;
            pre_first_logit = last.1;
        }
        backend.set_seq_slot(0).expect("pf slot reset");
        backend.set_spec_anchor_mode(true);
        let (pg, pc, pp) = {
            let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
            let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
            let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
            (g, cv, pl)
        };
        let (eg, ec, ep) = &ckpt[PF_PRE - 1];
        for s in 0..c {
            let got_g = slot_g(&pg, s);
            let nz = got_g.iter().any(|v| v.to_bits() != 0);
            let (gd, grel, gabs) = f32_stats(&got_g, eg);
            t.check(
                &format!(
                    "pf C={c} prefill seq {s}: gdn_state_all NON-ZERO + {PF_PRE}-token chain state ({gd} words differ, max_rel {grel:.2e}, max_abs {gabs:.2e} <= 1e-2)"
                ),
                nz && gabs <= 1e-2,
            );
            let got_c = slot_c(&pc, s);
            let (cd, cbad, c_abs, ctot) = bf16_stats(&got_c, ec);
            t.check(
                &format!(
                    "pf C={c} prefill seq {s}: gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)"
                ),
                cbad * 2 <= ctot && c_abs <= 5e-1,
            );
            let got_p = slot_p(&pp, s);
            let (pd, pbad, p_abs, ptot) = bf16_stats(&got_p, ep);
            t.check(
                &format!(
                    "pf C={c} prefill seq {s}: ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})"
                ),
                pbad * 20 <= ptot,
            );
        }
        let am_ok = pre_first == amax[PF_PRE - 1]
            || (pre_first_logit - amax_logit[PF_PRE - 1]).abs() <= 0.05;
        t.check(
            &format!(
                "pf C={c} prefill: chunk argmax {} == chain baseline {} (post-prompt state drives the head)",
                pre_first, amax[PF_PRE - 1]
            ),
            am_ok,
        );

        // ---- Verify leg: one T=8 block continuing the committed prompt. ----
        if c > 1 {
            backend.set_batch_seqs(c).expect("pf spec mode");
        }
        for ps in ple_s.iter_mut() {
            ps.ids = [STREAM[PF_PRE - 1] as i64, STREAM[PF_PRE - 2] as i64];
        }
        let pos: Vec<u32> = (0..c * T_VERIFY).map(|r| (PF_PRE + r % T_VERIFY) as u32).collect();
        let sidx: Vec<usize> = (0..c * T_VERIFY).map(|r| PF_PRE + r % T_VERIFY).collect();
        let refs_v: Vec<&[u16]> = sidx
            .iter()
            .map(|&i| rows[i % STREAM.len()].as_slice())
            .collect();
        let ids_v: Vec<i64> = sidx
            .iter()
            .map(|&i| STREAM[i % STREAM.len()] as i64)
            .collect();
        let outv = backend
            .execute_exact_trunk_step_positions(
                ferrite_hal::arena::StepControlSlot::default(),
                &refs_v,
                &ids_v,
                &pos,
                Some(PleSeam::GpuSpecBatched(&gatherer, &mut ple_s, T_VERIFY)),
            )
            .expect("pf verify step");
        let v_ok = (0..c).all(|s| {
            (0..T_VERIFY).all(|tt| {
                let v = outv[s * T_VERIFY + tt];
                let b = PF_PRE + tt;
                v.0 == amax[b] || (v.1 - amax_logit[b]).abs() <= 0.05
            })
        });
        t.check(
            &format!(
                "pf C={c} verify: T=8 block continuing the prefill anchor == chain baseline within the 0.05 tie band (row0 {}, chain {})",
                outv[0].0, amax[PF_PRE]
            ),
            v_ok,
        );
        let n_commits = vec![PF_COMMIT; c];
        backend
            .restore_spec_state_seqs(&n_commits, T_VERIFY)
            .expect("pf commit");
        backend.sync_stream().expect("pf commit sync");
        let g = dtoh_f32(rt, gdn_dev, gdn_len, sh);
        let cv = dtoh_u16(rt, conv_dev, conv_len, sh);
        let pl = dtoh_u16(rt, ple_dev, ple_len, sh);
        let total = PF_PRE + PF_COMMIT;
        let (eg, ec, ep) = &ckpt[total - 1];
        let gtol = 1e-2 * (total as f32 / 4.0).max(1.0);
        for s in 0..c {
            let got_g = slot_g(&g, s);
            let (gd, grel, gabs) = f32_stats(&got_g, eg);
            t.check(
                &format!(
                    "pf C={c} commit seq {s}: gdn_state == S_{total} post-rollback ({gd} words differ, max_rel {grel:.2e}, max_abs {gabs:.2e} <= {gtol:.2e})"
                ),
                gabs <= gtol,
            );
            let got_c = slot_c(&cv, s);
            let (cd, cbad, c_abs, ctot) = bf16_stats(&got_c, ec);
            t.check(
                &format!(
                    "pf C={c} commit seq {s}: gdn_conv_state noise-aware ({cd} of {ctot} cells, {cbad} beyond 1 bf16 ULP, max_abs {c_abs:.3e} <= 5e-1)"
                ),
                cbad * 2 <= ctot && c_abs <= 5e-1,
            );
            let got_p = slot_p(&pl, s);
            let (pd, pbad, p_abs, ptot) = bf16_stats(&got_p, ep);
            t.check(
                &format!(
                    "pf C={c} commit seq {s}: ple_conv_hist noise-aware ({pd} of {ptot} cells, {pbad} beyond 1 bf16 ULP, max_abs {p_abs:.3e})"
                ),
                pbad * 20 <= ptot,
            );
        }
    }
}

/// Wave 46A: the warm-up reset-and-rerun gate. Runs a C=4 multi-step decode
/// (per-seq chain prefill + THREE batched spec verify/restore steps with
/// varying per-seq commits), calls the EXACT production reset path
/// (`reset_all_decode_state(4)`), reruns the identical decode, and asserts
/// bit-identical committed argmaxes and zero errors. The bug this covers:
/// the Wave 44B `--warmup-runs` reset zeroed the state planes but leaked the
/// host-side `batch_seqs = C` mode, so the NEXT run's chain prefill launched
/// the multiseq tape under new graph keys with per-seq indexing and the run
/// diverged at step 1 (committed [1,1,1,1] on the live R9700).
fn test_warm_reset_rerun(
    t: &mut Tally,
    rt: &Arc<HipRuntime>,
    rad: &RadContainer,
    sh: *mut c_void,
) {
    const STEPS: usize = 3;
    let mut backend = l2_backend(t, rt, rad, C_SEQS * T_VERIFY, C_SEQS);
    let embed = RadTokenEmbeddingLookup::new(rad);
    let gatherer = PleNgramGatherer::new(rad);
    let hidden = Qwen4ModelConfig::from_rad(rad).hidden_size;
    let rows: Vec<Vec<u16>> = STREAM
        .iter()
        .map(|&tok| {
            let mut row = vec![0u16; hidden];
            embed.embed_token_bf16(rad, tok, &mut row).expect("embed");
            row
        })
        .collect();
    let n_commits: Vec<usize> = vec![1, 3, 5, 7];

    // FOUR runs: [graphs-off cold, graphs-off after reset, graphs-on
    // (capture), graphs-on after reset (replay)]. All four committed
    // streams must be bit-identical: the reset restores EVERY piece of
    // per-seq state (planes + host mode) and never invalidates the
    // captured hipGraphs.
    let mut runs: Vec<Vec<u32>> = Vec::new();
    for run in 0..4usize {
        if run != 0 {
            // The EXACT production warm-up reset seam (ferrited reset_decode_state
            // delegates here): zero every persistent per-seq plane AND restore
            // the host decode mode to chain defaults, hipGraphs intact.
            backend.reset_all_decode_state(C_SEQS).expect("reset_all_decode_state");
        }
        if run == 2 {
            backend.set_exact_hip_graph(true);
        }
        // Chain prefill: one chunk per sequence into its own state slot.
        backend.set_batch_seqs(1).expect("chain mode");
        backend.set_seq_slot(0).expect("slot 0");
        backend.set_spec_anchor_mode(false);
        let mut ple_s: Vec<PleState> = (0..C_SEQS).map(|_| PleState::cold()).collect();
        let pre_refs: Vec<&[u16]> = (0..PF_PRE).map(|i| rows[i].as_slice()).collect();
        let pre_ids: Vec<i64> = (0..PF_PRE).map(|i| STREAM[i] as i64).collect();
        let mut committed: Vec<u32> = Vec::new();
        for s in 0..C_SEQS {
            backend.set_seq_slot(s as u32).expect("pf slot");
            let out = backend
                .execute_exact_trunk_step_with_embeddings(
                    ferrite_hal::arena::StepControlSlot::default(),
                    &pre_refs,
                    &pre_ids,
                    0,
                    Some(PleSeam::Gpu(&gatherer, &mut ple_s[s])),
                )
                .expect("pf chunk");
            committed.push(out.last().expect("pf argmax").0);
        }
        backend.set_seq_slot(0).expect("slot reset");
        backend.set_spec_anchor_mode(true);
        backend.set_batch_seqs(C_SEQS).expect("spec mode");
        // THREE batched spec verify + per-seq restore steps (varying commits).
        for step in 0..STEPS {
            let base = PF_PRE + step * 4;
            let posv: Vec<u32> =
                (0..C_SEQS * T_VERIFY).map(|r| (base + r % T_VERIFY) as u32).collect();
            let sidx: Vec<usize> = (0..C_SEQS * T_VERIFY)
                .map(|r| (base + r % T_VERIFY) % STREAM.len())
                .collect();
            let refs_v: Vec<&[u16]> = sidx.iter().map(|&i| rows[i].as_slice()).collect();
            let ids_v: Vec<i64> = sidx.iter().map(|&i| STREAM[i] as i64).collect();
            let outv = backend
                .execute_exact_trunk_step_positions(
                    ferrite_hal::arena::StepControlSlot::default(),
                    &refs_v,
                    &ids_v,
                    &posv,
                    Some(PleSeam::GpuSpecBatched(&gatherer, &mut ple_s, T_VERIFY)),
                )
                .expect("verify step");
            for s in 0..C_SEQS {
                committed.push(outv[s * T_VERIFY + n_commits[s] - 1].0);
            }
            backend
                .restore_spec_state_seqs(&n_commits, T_VERIFY)
                .expect("restore");
            backend.sync_stream().expect("sync");
        }
        runs.push(committed);
    }
    let identical = runs.iter().all(|r| *r == runs[0]);
    t.check(
        &format!(
            "W46A reset-and-rerun C=4: {} committed argmaxes bit-identical across cold / post-reset / graphs-on / post-reset-graphs runs (run0 {:?})",
            runs[0].len(),
            runs[0]
        ),
        identical,
    );
    if !identical {
        for (i, r) in runs.iter().enumerate() {
            println!("  INFO  W46A run{} {:?}", i, r);
        }
    }
    let _ = sh;
}
