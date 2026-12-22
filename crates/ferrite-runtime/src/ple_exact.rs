//! Wave 23B — exact Layer-1 PLE N-gram engine for Qwen4-35B-A3B:
//! n-gram ID hashing, grouped RMSNorm gate, and dilated causal conv.
//!
//! Zero-copy: every weight plane is borrowed from the `RadContainer` mmap (0 B VRAM,
//! 0 bulk copy). The engine is pure CPU: exact n-gram hashing (checkpoint
//! `ple_mult` / `ple_vocab_sizes` / `ple_offsets`, EOS-collapsed shifts), the 16-row
//! E4M3 table gather under the fixed BF16 scalar, the rotated-int8 key/value
//! projections (dequantized once, FWHT-128 undone), the grouped RMSNorm gate with
//! the signed square root, the value projection, and the dilated depthwise causal
//! conv with `out = gv + silu(conv(gvn))` and a persistent 9-slot conv state that
//! carries across prefill and decode steps.
//!
//! Injection shape: `[T, hc * n_embd] = [T, 4, 2048]` f32 (BF16 seams rounded at
//! every activation buffer store: e, k, v, gv, gvn, out).

use ferrite_weights::rad::{plane_role, RadContainer, RAD_MAX_RANK};
use ferrite_weights::{decode_bf16_to_f32, decode_e4m3_to_f32, fwht_128_inplace};

/// Hyper-connection streams (`hc_count`).
pub const PLE_HC: usize = 4;
/// Residual width (`n_embd`).
pub const PLE_N_EMBD: usize = 2048;
/// `hc * n_embd` — the injection width and the conv channel count.
pub const PLE_HN: usize = PLE_HC * PLE_N_EMBD;
/// `ngram_size`.
pub const PLE_NGRAM: usize = 3;
/// `(ngram - 1) * heads_per_ngram` = 2 * 8.
pub const PLE_HEADS: usize = 16;
/// PLE heads per n-gram order (`heads_per_ngram`).
pub const PLE_HEADS_PER_NGRAM: usize = 8;
/// The table's row width (`ple_embed_dim / heads`).
pub const PLE_HEAD_DIM: usize = 128;
/// `ple_embed_dim` = heads * head_dim.
pub const PLE_EMBED_DIM: usize = PLE_HEADS * PLE_HEAD_DIM;
/// `ple_conv_kernel_size`.
pub const PLE_CONV_WIDTH: usize = 4;
/// `conv_dilation = ngram_size`.
pub const PLE_DILATION: usize = PLE_NGRAM;
/// Carried conv history `(width - 1) * dilation`.
pub const PLE_HIST: usize = (PLE_CONV_WIDTH - 1) * PLE_DILATION;
/// `eos_token_id`.
pub const PLE_EOS: i64 = 248044;
/// The gate's norm eps (`geom.eps` <- `rms_norm_eps`) and the signed-sqrt floor.
pub const PLE_EPS: f32 = 1e-6;
pub const PLE_GATE_EPS: f32 = 1e-6;
/// `g.wadd` for the non-GGUF container: every gain reads `1 + w`.
pub const PLE_WADD: f32 = 1.0;

/// One sequence's persistent PLE state: the committed-id window (cold = EOS) and
/// the dilated conv history (cold = zeros), both across prefill + decode steps.
#[derive(Clone)]
pub struct PleState {
    /// The `ngram - 1 = 2` committed ids before the next step, newest last.
    pub ids: [i64; PLE_NGRAM - 1],
    /// `[PLE_HIST][PLE_HN]` conv history: `hist[i]` is the `gnv` value at
    /// relative position `i - PLE_HIST` from the next step's first row.
    pub conv: Vec<f32>,
}

impl PleState {
    /// Cold state: the id window is EOS (not zero — zero is a real token id) and
    /// the conv window is zeros (`has_init` 0 semantics).
    pub fn cold() -> Self {
        Self {
            ids: [PLE_EOS; PLE_NGRAM - 1],
            conv: vec![0.0f32; PLE_HIST * PLE_HN],
        }
    }
}

/// Exact dequantized PLE weights, borrowed zero-copy from the container mmap.
///
/// `ple_key` / `ple_value` are `affine` i8 + per-(row, 128-K) BF16 scales under
/// `transform=fwht128`: the stored scale already carries the transform's 1/128, so
/// one FWHT-128 per 128 group over `code * scale` recovers the logical weight row.
/// The dequantization happens once per engine (32 MB of f32), never per token.
///
/// Wave 27A: the n-gram half (table + hash constants + gather) lives in
/// [`PleNgramGatherer`]; the GPU PLE path builds a gatherer ONLY (no 32 MB
/// dequantization) and this engine delegates its `ngram_ids` / `gather` to it.
pub struct PleExact<'a> {
    /// Wave 27A: the shared CPU n-gram gatherer (table + hash constants).
    gatherer: PleNgramGatherer<'a>,
    // --- dequantized projections (logical f32, FWHT undone) ---
    key_w: Vec<f32>,  // [PLE_HN][PLE_EMBED_DIM]
    value_w: Vec<f32>, // [PLE_N_EMBD][PLE_EMBED_DIM]
    // --- gains (BF16 planes decoded to f32) ---
    norm_key: Vec<f32>,  // [PLE_HN]
    norm_query: Vec<f32>, // [PLE_HN]
    norm_conv: Vec<f32>,  // [PLE_HN]
    conv1d: Vec<f32>,     // [PLE_HN][PLE_CONV_WIDTH]
}

/// Wave 27A — the CPU-only half of the zero-sync GPU PLE path: the exact
/// n-gram hashing ([`PleExact::ngram_ids`]) plus the 16-row E4M3 table
/// gather ([`PleExact::gather`]) over the zero-copy CPU mmap, encoded to
/// the `[T, 2048]` BF16 words the GPU kernels consume. Loading a gatherer
/// reads ONLY the `blk.1.ple_ngram` table + the three i64 hash-constant
/// planes — no 32 MB f32 `key_w` / `value_w` dequantization, no gain
/// decode (the GPU reads the gains from VRAM). One token costs one 16-row
/// gather + BF16 encode: < 20 us per token on the Zen CPU.
pub struct PleNgramGatherer<'a> {
    table: &'a [u8],
    #[allow(dead_code)]
    table_scale: f32,
    n_rows: u64,
    mult: [i64; PLE_NGRAM],
    vocab_sizes: [i64; PLE_HEADS],
    offsets: [i64; PLE_HEADS],
    e4m3_to_bf16_lut: [u16; 256],
    e4m3_to_f32_lut: [f32; 256],
}

/// Small-batch threshold for [`PleNgramGatherer::gather_tokens_bf16_serial`]:
/// batches up to this many tokens compute all `T * 16` row byte offsets on
/// the stack and prefetch every row before reading row 0.
const PLE_SERIAL_PREFETCH_ALL_MAX_T: usize = 32;

/// Prefetch one 128-byte E4M3 table row (two 64-byte cache lines) into L1.
///
/// # Safety
/// `base + PLE_HEAD_DIM <= table.len()` must hold for the backing `table_ptr`.
#[inline(always)]
unsafe fn prefetch_row_t0(table_ptr: *const u8, base: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
            table_ptr.add(base) as *const i8,
        );
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(
            table_ptr.add(base + 64) as *const i8,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (table_ptr, base);
    }
}

/// Wave 34B — one `MADV_WILLNEED` syscall: queue the kernel's async NVMe
/// read for the pages covering `[ptr, ptr + len)`. The `.rad` table is a
/// 19.07 GiB disk-backed `MAP_PRIVATE` mmap; a cold row read costs a
/// serial ~190 us minor fault, so firing the whole burst up front lets
/// Linux queue every read in parallel instead.
#[inline]
pub fn madvise_willneed(ptr: *const u8, len: usize) {
    debug_assert!(!ptr.is_null() && len > 0);
    let rc = unsafe { libc::madvise(ptr.cast_mut().cast(), len, libc::MADV_WILLNEED) };
    debug_assert_eq!(rc, 0, "madvise(MADV_WILLNEED) failed");
}

/// Wave 47B / 92: what [`prefault_plane`] / [`prefault_plane_opts`] did —
/// bytes covered, wall-clock ms, whether `mlock` pinned the range (`false` is
/// the normal outcome when `RLIMIT_MEMLOCK` is smaller than the plane or
/// `allow_mlock` is `false`; the pages stay in the page cache either way),
/// any captured `mlock` errno, and the queried `RLIMIT_MEMLOCK` limit.
#[derive(Clone, Copy, Debug)]
pub struct PrefaultReport {
    pub bytes: usize,
    pub ms: f64,
    pub mlocked: bool,
    pub mlock_errno: Option<i32>,
    pub rlimit_memlock_bytes: Option<u64>,
}

/// Query `RLIMIT_MEMLOCK` and best-effort raise `rlim_cur` up to `rlim_max`
/// when `rlim_cur < rlim_max` (non-fatal on `EPERM` or other errors).
/// Returns the resulting soft limit in bytes (`u64::MAX` for `RLIM_INFINITY`),
/// or `None` if `getrlimit` fails.
fn query_and_raise_rlimit_memlock() -> Option<u64> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
    if rc != 0 {
        return None;
    }
    let can_raise = rl.rlim_cur != libc::RLIM_INFINITY
        && (rl.rlim_max == libc::RLIM_INFINITY || rl.rlim_cur < rl.rlim_max);
    if can_raise {
        let raised = libc::rlimit {
            rlim_cur: rl.rlim_max,
            rlim_max: rl.rlim_max,
        };
        if unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &raised) } == 0 {
            rl.rlim_cur = rl.rlim_max;
        }
    }
    if rl.rlim_cur == libc::RLIM_INFINITY {
        Some(u64::MAX)
    } else {
        Some(rl.rlim_cur as u64)
    }
}

/// Parse `MemAvailable:` (in KiB) from `/proc/meminfo` text into bytes.
fn parse_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

/// Wave 92: read `/proc/meminfo` `MemAvailable:` (KiB -> bytes) so callers
/// can enforce a strict headroom floor (e.g., `>= 16 GiB`) before optionally
/// calling `hipHostRegister` userptr pinning on host planes.
pub fn mem_available_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo_available_bytes(&contents)
}

/// Wave 47B: synchronously pre-fault a host-read mmap plane (the 1.0 GiB
/// `token_embd` codes plane, the PLE n-gram table) at startup so no decode
/// step pays a cold ~190 us NVMe page fault mid-run. Delegates to
/// [`prefault_plane_opts`] with `allow_mlock = true`.
pub fn prefault_plane(plane: &[u8], threads: usize) -> PrefaultReport {
    prefault_plane_opts(plane, threads, true)
}

/// Wave 47B / 92: synchronously pre-fault a host-read mmap plane with explicit
/// `allow_mlock` control:
/// 1. one `MADV_WILLNEED` over the whole range queues the kernel's parallel
///    readahead (the Wave 34B per-row bursts only cover rows already known);
/// 2. a parallel read-touch of every 4 KiB page makes every page resident
///    before returning (`threads` clamped to `1..=16`);
/// 3. when `allow_mlock` is `true`, queries `RLIMIT_MEMLOCK` (raising
///    `rlim_cur` up to `rlim_max` on a best-effort, non-fatal basis) and calls
///    `libc::mlock`, capturing any raw OS errno in `mlock_errno` without failing.
pub fn prefault_plane_opts(plane: &[u8], threads: usize, allow_mlock: bool) -> PrefaultReport {
    let t0 = std::time::Instant::now();
    let n = plane.len();
    if n == 0 {
        let rlimit_memlock_bytes = if allow_mlock {
            query_and_raise_rlimit_memlock()
        } else {
            None
        };
        return PrefaultReport {
            bytes: 0,
            ms: 0.0,
            mlocked: false,
            mlock_errno: None,
            rlimit_memlock_bytes,
        };
    }
    madvise_willneed(plane.as_ptr(), n);
    let touch = |chunk: &[u8]| {
        // Read one byte per 4 KiB page; black_box keeps the loads (the page
        // fault happens on the load itself, the value is irrelevant).
        let mut acc: u64 = 0;
        let mut off = 0usize;
        while off < chunk.len() {
            acc = acc.wrapping_add(chunk[off] as u64);
            off += 4096;
        }
        std::hint::black_box(acc);
    };
    let threads = threads.clamp(1, 16);
    if threads == 1 {
        touch(plane);
    } else {
        let chunk = n.div_ceil(threads);
        std::thread::scope(|sc| {
            plane.chunks(chunk).for_each(|c| {
                sc.spawn(move || touch(c));
            });
        });
    }
    let (mlocked, mlock_errno, rlimit_memlock_bytes) = if allow_mlock {
        let rlimit = query_and_raise_rlimit_memlock();
        // Best-effort mlock: non-fatal when RLIMIT_MEMLOCK is smaller (the
        // default 8 MiB user limit cannot hold even the 1 GiB embedding plane);
        // the kernel returns ENOMEM/EPERM and the pages simply stay evictable.
        let rc = unsafe { libc::mlock(plane.as_ptr().cast::<libc::c_void>(), n) };
        if rc == 0 {
            (true, None, rlimit)
        } else {
            (false, std::io::Error::last_os_error().raw_os_error(), rlimit)
        }
    } else {
        (false, None, None)
    };
    PrefaultReport {
        bytes: n,
        ms: t0.elapsed().as_secs_f64() * 1e3,
        mlocked,
        mlock_errno,
        rlimit_memlock_bytes,
    }
}

/// Wave 34B — the committed-id window token `t` of a `gather_tokens_bf16`
/// call hashes against. The per-token roll (`state.ids = [tok, ids[0]]`)
/// is pure integer math over the INITIAL window, so the prefetch walk and
/// the parallel gather threads agree on every id without mutating state:
/// t = 0 -> `state.ids`; t = 1 -> `[tokens[0], state.ids[0]]`;
/// t >= 2 -> `[tokens[t - 1], tokens[t - 2]]`.
fn window_for(state: &PleState, tokens: &[i64], t: usize) -> [i64; PLE_NGRAM - 1] {
    match t {
        0 => state.ids,
        1 => [tokens[0], state.ids[0]],
        _ => [tokens[t - 1], tokens[t - 2]],
    }
}

impl<'a> PleNgramGatherer<'a> {
    /// Load ONLY the E4M3 table + the hash constants (the gatherer half of
    /// [`PleExact::new`]): no projection dequantization, no gain decode.
    /// Panics when an entry or plane is absent (fail-closed).
    pub fn new(rad: &'a RadContainer) -> Self {
        let (table, table_scale, n_rows) = PleExact::table(rad);
        let (mult, vocab_sizes, offsets) = PleExact::hash_constants(rad);
        Self::from_parts(table, table_scale, n_rows, mult, vocab_sizes, offsets)
    }

    fn from_parts(
        table: &'a [u8],
        table_scale: f32,
        n_rows: u64,
        mult: [i64; PLE_NGRAM],
        vocab_sizes: [i64; PLE_HEADS],
        offsets: [i64; PLE_HEADS],
    ) -> Self {
        assert!(n_rows > 0, "ple_ngram n_rows must be > 0");
        let total_bytes = (n_rows as usize)
            .checked_mul(PLE_HEAD_DIM)
            .expect("ple_ngram table size overflow");
        assert!(
            table.len() >= total_bytes,
            "ple_ngram table shorter than n_rows * PLE_HEAD_DIM ({} < {total_bytes})",
            table.len()
        );
        let mut e4m3_to_f32_lut = [0.0f32; 256];
        let mut e4m3_to_bf16_lut = [0u16; 256];
        for b in 0..256 {
            let rounded = bf16_round(decode_e4m3_to_f32(b as u8) * table_scale);
            e4m3_to_f32_lut[b] = rounded;
            e4m3_to_bf16_lut[b] = f32_to_bf16_bits(rounded);
        }
        Self {
            table,
            table_scale,
            n_rows,
            mult,
            vocab_sizes,
            offsets,
            e4m3_to_bf16_lut,
            e4m3_to_f32_lut,
        }
    }

    #[inline(always)]
    fn assert_table_bounds(&self) {
        assert!(self.n_rows > 0, "ple_ngram n_rows must be > 0");
        assert!(
            (self.n_rows as usize)
                .checked_mul(PLE_HEAD_DIM)
                .is_some_and(|n| n <= self.table.len()),
            "ple_ngram table shorter than n_rows * PLE_HEAD_DIM"
        );
    }

    #[inline(always)]
    fn row_byte_offset(&self, id: i64) -> usize {
        let row = (id.max(0) as u64) % self.n_rows;
        row as usize * PLE_HEAD_DIM
    }

    #[inline(always)]
    fn row_bases_for_token(
        &self,
        tok: i64,
        window: &[i64; PLE_NGRAM - 1],
    ) -> [usize; PLE_HEADS] {
        let ids = self.ngram_ids(tok, window);
        let mut bases = [0usize; PLE_HEADS];
        for h in 0..PLE_HEADS {
            bases[h] = self.row_byte_offset(ids[h]);
        }
        bases
    }

    /// Copy and E4M3->BF16-LUT-convert one 128-byte row at byte offset `base`
    /// into `dst` (`PLE_HEAD_DIM` u16 words).
    ///
    /// # Safety
    /// `base + PLE_HEAD_DIM <= self.table.len()` and `dst.len() == PLE_HEAD_DIM`.
    #[inline(always)]
    unsafe fn copy_row_bf16_unchecked(&self, base: usize, dst: &mut [u16]) {
        debug_assert!(base + PLE_HEAD_DIM <= self.table.len());
        debug_assert_eq!(dst.len(), PLE_HEAD_DIM);
        let src = unsafe { &*(self.table.as_ptr().add(base) as *const [u8; PLE_HEAD_DIM]) };
        let lut = &self.e4m3_to_bf16_lut;
        for (d_slot, &b) in dst.iter_mut().zip(src.iter()) {
            *d_slot = lut[b as usize];
        }
    }

    /// Gather 16 table rows at byte offsets `bases` into `out_row`
    /// (`[PLE_EMBED_DIM]` BF16 words) using `e4m3_to_bf16_lut`.
    ///
    /// # Safety
    /// Every `base` in `bases` must satisfy `base + PLE_HEAD_DIM <= self.table.len()`,
    /// and `out_row.len() == PLE_EMBED_DIM`.
    #[inline(always)]
    unsafe fn gather_bases_bf16_unchecked(
        &self,
        bases: &[usize; PLE_HEADS],
        out_row: &mut [u16],
    ) {
        debug_assert_eq!(out_row.len(), PLE_EMBED_DIM);
        for (&base, dst) in bases.iter().zip(out_row.chunks_exact_mut(PLE_HEAD_DIM)) {
            unsafe { self.copy_row_bf16_unchecked(base, dst) };
        }
    }

    /// Gather `tokens[start..end]` into `out_slice` (`(end - start) * PLE_EMBED_DIM`
    /// BF16 words) using `init_state` as the pre-`tokens[0]` window, with
    /// 1-token-ahead T0 software prefetching and `e4m3_to_bf16_lut`.
    fn gather_range_bf16_prefetch1(
        &self,
        init_state: &PleState,
        tokens: &[i64],
        start: usize,
        end: usize,
        out_slice: &mut [u16],
    ) {
        let count = end - start;
        assert_eq!(out_slice.len(), count * PLE_EMBED_DIM);
        if count == 0 {
            return;
        }
        self.assert_table_bounds();
        let table_ptr = self.table.as_ptr();

        let mut cur_bases =
            self.row_bases_for_token(tokens[start], &window_for(init_state, tokens, start));
        for &base in &cur_bases {
            // SAFETY: `assert_table_bounds()` + `% self.n_rows` in `row_byte_offset`
            // guarantees `base + PLE_HEAD_DIM <= self.table.len()`.
            unsafe { prefetch_row_t0(table_ptr, base) };
        }

        let mut out_chunks = out_slice.chunks_exact_mut(PLE_EMBED_DIM);
        for t in start..end {
            let next_bases = if t + 1 < end {
                let nb = self.row_bases_for_token(
                    tokens[t + 1],
                    &window_for(init_state, tokens, t + 1),
                );
                for &base in &nb {
                    // SAFETY: same invariant as above.
                    unsafe { prefetch_row_t0(table_ptr, base) };
                }
                Some(nb)
            } else {
                None
            };

            let out_row = out_chunks.next().unwrap();
            // SAFETY: every offset in `cur_bases` came from `row_byte_offset` after
            // `assert_table_bounds()`, and `out_chunks` yields slices of `PLE_EMBED_DIM`.
            unsafe { self.gather_bases_bf16_unchecked(&cur_bases, out_row) };
            if let Some(nb) = next_bases {
                cur_bases = nb;
            }
        }
    }

    pub fn n_rows(&self) -> u64 {
        self.n_rows
    }

    /// Wave 47B: the raw E4M3 table slice (the host-read mmap region the
    /// gather faults through) — the input for [`prefault_plane`].
    pub fn table_slice(&self) -> &[u8] {
        self.table
    }

    /// The 16 n-gram head rows for one token given the
    /// committed-id window. Heads 0..7 hash the 2-gram, heads 8..15 the 3-gram;
    /// `mixed` is non-negative so `%` is the floor modulus; the EOS rule collapses
    /// to "once a shift falls back to EOS, every deeper shift is EOS".
    pub fn ngram_ids(&self, tok: i64, window: &[i64; PLE_NGRAM - 1]) -> [i64; PLE_HEADS] {
        // hist(p - k): window[0] is the newest committed predecessor (tok[p-1]),
        // window[1] the one before it (tok[p-2]); cold = EOS. Once a shift falls
        // back to EOS, every deeper shift is EOS.
        let sh0 = tok;
        let sh1 = window[0];
        let sh2 = if sh1 == PLE_EOS { PLE_EOS } else { window[1] };
        let m0 = sh0.wrapping_mul(self.mult[0]);
        let m1 = sh1.wrapping_mul(self.mult[1]);
        let mixed2 = m0 ^ m1;
        let mixed3 = mixed2 ^ sh2.wrapping_mul(self.mult[2]);
        let mut ids = [0i64; PLE_HEADS];
        for h in 0..PLE_HEADS {
            let mixed = if h < PLE_HEADS_PER_NGRAM { mixed2 } else { mixed3 };
            ids[h] = mixed % self.vocab_sizes[h] + self.offsets[h];
        }
        ids
    }

    /// `embed_lookup_q` (ref_gemm.cpp): the gathered embedding for one token —
    /// 16 table rows concatenated to `[PLE_EMBED_DIM]`, each element the E4M3 row
    /// byte times the fixed BF16 scalar, the product rounded once to BF16.
    pub fn gather(&self, ids: &[i64; PLE_HEADS], out: &mut [f32; PLE_EMBED_DIM]) {
        debug_assert_eq!(out.len(), PLE_EMBED_DIM);
        for h in 0..PLE_HEADS {
            let base = self.row_byte_offset(ids[h]);
            let src = &self.table[base..base + PLE_HEAD_DIM];
            let dst = &mut out[h * PLE_HEAD_DIM..(h + 1) * PLE_HEAD_DIM];
            for (d_slot, &b) in dst.iter_mut().zip(src.iter()) {
                *d_slot = self.e4m3_to_f32_lut[b as usize];
            }
        }
    }

    /// Wave 34B — the cold-page prefetch burst: compute ALL `(t, head)`
    /// table byte addresses up front (pure integer math, < 1 us) and fire
    /// one `MADV_WILLNEED` per 128 B row so Linux queues every NVMe read
    /// in ONE parallel burst. The live T=8 DFlash2 verify otherwise pays
    /// up to 128 serial ~190 us cold-page faults inside `gather`
    /// (~15 ms of host stall between the Stage-0 and Stage-1 launches);
    /// with the burst fired before the Stage-0 GPU launch, the reads
    /// overlap 100% with the Layer-0 tape + the embedding H2D.
    pub fn prefetch_tokens(&self, state: &PleState, token_ids: &[i64]) {
        for (t, &tok) in token_ids.iter().enumerate() {
            let ids = self.ngram_ids(tok, &window_for(state, token_ids, t));
            for h in 0..PLE_HEADS {
                let base = self.row_byte_offset(ids[h]);
                let ptr = unsafe { self.table.as_ptr().add(base) };
                madvise_willneed(ptr, PLE_HEAD_DIM);
            }
        }
    }

    /// Wave 34B — the whole-chunk CPU gather for the GPU PLE path: hash each
    /// token's 16 head rows against `state.ids`, gather + BF16-encode the
    /// 4 KiB row into `out_e_bf16` (`[T * PLE_EMBED_DIM]` words, row-major),
    /// and roll the committed-id window once per token (the `step`
    /// write-back rule: `window[0]` = newest committed id).
    ///
    /// Always fires the [`prefetch_tokens`](Self::prefetch_tokens)
    /// `MADV_WILLNEED` burst across ALL tokens BEFORE copying bytes, and
    /// at `tokens.len() >= 2` copies the rows in parallel
    /// (`std::thread::scope`, one thread per token, zero heap
    /// allocations — the output is sliced with `chunks_mut`). The rows
    /// are independent pure functions of their token's id window, so the
    /// output is bit-identical to [`gather_tokens_bf16_serial`].
    pub fn gather_tokens_bf16(
        &self,
        state: &mut PleState,
        tokens: &[i64],
        out_e_bf16: &mut [u16],
    ) {
        assert_eq!(out_e_bf16.len(), tokens.len() * PLE_EMBED_DIM);
        self.prefetch_tokens(state, tokens);
        if tokens.len() < 2 {
            self.gather_tokens_bf16_serial(state, tokens, out_e_bf16);
            return;
        }
        self.assert_table_bounds();
        let mut chunks = out_e_bf16.chunks_mut(PLE_EMBED_DIM);
        std::thread::scope(|scope| {
            for (t, &tok) in tokens.iter().enumerate() {
                let bases = self.row_bases_for_token(tok, &window_for(state, tokens, t));
                let out = chunks.next().unwrap();
                scope.spawn(move || {
                    // SAFETY: `assert_table_bounds()` + `% self.n_rows` guarantees
                    // every offset in `bases` has `base + PLE_HEAD_DIM <= self.table.len()`,
                    // and `chunks_mut(PLE_EMBED_DIM)` yields slices of length `PLE_EMBED_DIM`.
                    unsafe { self.gather_bases_bf16_unchecked(&bases, out) };
                });
            }
        });
        // Roll the window once per token (the serial path's write-back).
        for &tok in tokens {
            state.ids = [tok, state.ids[0]];
        }
    }

    /// Wave 81 — bounded-thread parallel gather for wide cold-page prefill
    /// chunks (`T = 16..256` under `FERRITE_NO_PREFAULT=1`): partitions `tokens`
    /// across at most `max_threads` scoped workers so NVMe page faults run at
    /// high queue depth instead of QD=1 serial faulting, without spawning 256
    /// threads per chunk. Bit-identical to [`gather_tokens_bf16_serial`].
    pub fn gather_tokens_bf16_bounded(
        &self,
        state: &mut PleState,
        tokens: &[i64],
        out_e_bf16: &mut [u16],
        max_threads: usize,
    ) {
        assert_eq!(out_e_bf16.len(), tokens.len() * PLE_EMBED_DIM);
        let n_workers = max_threads.max(1).min(tokens.len());
        if n_workers <= 1 {
            self.gather_tokens_bf16_serial(state, tokens, out_e_bf16);
            return;
        }
        let init_state: &PleState = &*state;
        let per_worker = tokens.len().div_ceil(n_workers);
        std::thread::scope(|scope| {
            let mut rest = out_e_bf16;
            for w in 0..n_workers {
                let start = w * per_worker;
                if start >= tokens.len() {
                    break;
                }
                let end = (start + per_worker).min(tokens.len());
                let count = end - start;
                let (slice, tail) = rest.split_at_mut(count * PLE_EMBED_DIM);
                rest = tail;
                scope.spawn(move || {
                    self.gather_range_bf16_prefetch1(init_state, tokens, start, end, slice);
                });
            }
        });
        for &tok in tokens {
            state.ids = [tok, state.ids[0]];
        }
    }

    /// The Wave 27A serial gather (optimized in Wave 89 with LUT + T0 prefetch):
    /// for small decode batches (`tokens.len() <= 32`), computes all row byte
    /// offsets upfront on the stack, issues `_mm_prefetch::<_MM_HINT_T0>` on
    /// both 64B cache lines of every row before reading row 0, and fills
    /// `out_e_bf16` in one pass via `e4m3_to_bf16_lut`. Wider chunks use
    /// 1-token-ahead T0 prefetching and the same LUT.
    pub fn gather_tokens_bf16_serial(
        &self,
        state: &mut PleState,
        tokens: &[i64],
        out_e_bf16: &mut [u16],
    ) {
        assert_eq!(out_e_bf16.len(), tokens.len() * PLE_EMBED_DIM);
        if tokens.is_empty() {
            return;
        }
        self.assert_table_bounds();
        if tokens.len() <= PLE_SERIAL_PREFETCH_ALL_MAX_T {
            let mut bases = [0usize; PLE_SERIAL_PREFETCH_ALL_MAX_T * PLE_HEADS];
            let mut n_rows_batch = 0usize;
            for &tok in tokens {
                let ids = self.ngram_ids(tok, &state.ids);
                for h in 0..PLE_HEADS {
                    bases[n_rows_batch + h] = self.row_byte_offset(ids[h]);
                }
                n_rows_batch += PLE_HEADS;
                state.ids = [tok, state.ids[0]];
            }
            let table_ptr = self.table.as_ptr();
            for &base in &bases[..n_rows_batch] {
                // SAFETY: `assert_table_bounds()` + `% self.n_rows` in `row_byte_offset`
                // guarantees `base + PLE_HEAD_DIM <= self.table.len()`.
                unsafe { prefetch_row_t0(table_ptr, base) };
            }
            for (&base, dst) in bases[..n_rows_batch]
                .iter()
                .zip(out_e_bf16.chunks_exact_mut(PLE_HEAD_DIM))
            {
                // SAFETY: `base + PLE_HEAD_DIM <= self.table.len()` and `chunks_exact_mut`
                // yields slices of length `PLE_HEAD_DIM`.
                unsafe { self.copy_row_bf16_unchecked(base, dst) };
            }
            return;
        }

        self.gather_range_bf16_prefetch1(state, tokens, 0, tokens.len(), out_e_bf16);
        for &tok in tokens {
            state.ids = [tok, state.ids[0]];
        }
    }
}

/// Exact IEEE BF16 round-to-nearest-even encode to the stored u16 words —
/// the `ferrite_f32_to_bf16` twin (every activation buffer is BF16).
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    ((bits + rounding) >> 16) as u16
}

impl<'a> PleExact<'a> {
    /// Load every `blk.1.ple_*` plane from the container and dequantize the two
    /// projections once. Panics when an entry or plane is absent (fail-closed).
    ///
    /// Wave 27A: the table + hash constants load through [`PleNgramGatherer`]
    /// (the GPU PLE path builds the gatherer alone and skips this dequant).
    pub fn new(rad: &'a RadContainer) -> Self {
        let gatherer = PleNgramGatherer::new(rad);
        let key_w = Self::dequant_projected(rad, "blk.1.ple_key.weight", PLE_HN, PLE_EMBED_DIM);
        let value_w =
            Self::dequant_projected(rad, "blk.1.ple_value.weight", PLE_N_EMBD, PLE_EMBED_DIM);
        Self {
            gatherer,
            key_w,
            value_w,
            norm_key: Self::bf16_plane(rad, "blk.1.ple_norm_key.weight"),
            norm_query: Self::bf16_plane(rad, "blk.1.ple_norm_query.weight"),
            norm_conv: Self::bf16_plane(rad, "blk.1.ple_norm_conv.weight"),
            conv1d: Self::bf16_plane(rad, "blk.1.ple_conv.weight"),
        }
    }

    fn find_entry(rad: &RadContainer, name: &str) -> (u64, u32, Vec<i64>) {
        for i in 0..rad.header().dir_count as usize {
            let e = rad.entry_raw(i);
            if rad.get_str(e.name) == name {
                let rank = (e.rank as usize).min(RAD_MAX_RANK);
                return (e.plane_first, e.n_planes, e.shape[..rank].to_vec());
            }
        }
        panic!("{name}: absent from the container directory");
    }

    /// The E4M3 table plane + its one-element BF16 scale plane (both inside the
    /// `blk.1.ple_ngram.weight` entry) and the padded row count from its shape.
    fn table(rad: &RadContainer) -> (&[u8], f32, u64) {
        let (plane_first, n_planes, shape) = Self::find_entry(rad, "blk.1.ple_ngram.weight");
        let enc = rad.encoding_raw(
            rad.entry_raw(
                (0..rad.header().dir_count as usize)
                    .find(|&i| rad.get_str(rad.entry_raw(i).name) == "blk.1.ple_ngram.weight")
                    .expect("ple_ngram entry"),
            )
            .enc,
        );
        let mut codes: &[u8] = &[];
        let mut scale: &[u8] = &[];
        for p in 0..n_planes as usize {
            let pl = rad.plane_raw(plane_first + p as u64);
            let bytes = rad.plane_bytes(pl).expect("ple_ngram plane bytes");
            match plane_role(&enc.plane[p]) {
                "codes" => codes = bytes,
                "scale" => scale = bytes,
                _ => {}
            }
        }
        assert!(!codes.is_empty(), "ple_ngram codes plane empty");
        let n_rows = if shape.len() >= 2 {
            shape[0] as u64
        } else {
            (codes.len() / PLE_HEAD_DIM) as u64
        };
        let table_scale = if scale.len() >= 2 {
            decode_bf16_to_f32(u16::from_le_bytes([scale[0], scale[1]]))
        } else {
            1.0 // an absent scale means 1
        };
        (codes, table_scale, n_rows)
    }

    fn i64_plane(rad: &RadContainer, name: &str) -> Vec<i64> {
        let (plane_first, _, _) = Self::find_entry(rad, name);
        let pl = rad.plane_raw(plane_first);
        let bytes = rad.plane_bytes(pl).expect("i64 plane bytes");
        bytes
            .chunks_exact(8)
            .map(|c| {
                i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
            })
            .collect()
    }

    fn hash_constants(rad: &RadContainer) -> ([i64; PLE_NGRAM], [i64; PLE_HEADS], [i64; PLE_HEADS]) {
        let mult = Self::i64_plane(rad, "blk.1.ple_mult");
        let vocab = Self::i64_plane(rad, "blk.1.ple_vocab_sizes");
        let off = Self::i64_plane(rad, "blk.1.ple_offsets");
        assert!(mult.len() >= PLE_NGRAM, "ple_mult too short");
        assert!(vocab.len() >= PLE_HEADS, "ple_vocab_sizes too short");
        assert!(off.len() >= PLE_HEADS, "ple_offsets too short");
        let m = [mult[0], mult[1], mult[2]];
        let mut v = [0i64; PLE_HEADS];
        let mut o = [0i64; PLE_HEADS];
        v.copy_from_slice(&vocab[..PLE_HEADS]);
        o.copy_from_slice(&off[..PLE_HEADS]);
        (m, v, o)
    }

    fn bf16_plane(rad: &RadContainer, name: &str) -> Vec<f32> {
        let (plane_first, _, _) = Self::find_entry(rad, name);
        let pl = rad.plane_raw(plane_first);
        let bytes = rad.plane_bytes(pl).expect("bf16 plane bytes");
        bytes
            .chunks_exact(2)
            .map(|c| decode_bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    /// Dequantize one rotated-int8 projection to logical f32 rows:
    /// `row[j] = fwht128(code[j][g] * bf16_scale[j][g])` per 128-column group.
    fn dequant_projected(rad: &RadContainer, name: &str, rows: usize, cols: usize) -> Vec<f32> {
        let (plane_first, n_planes, _) = Self::find_entry(rad, name);
        let e_idx = (0..rad.header().dir_count as usize)
            .find(|&i| rad.get_str(rad.entry_raw(i).name) == name)
            .expect("entry");
        let enc = rad.encoding_raw(rad.entry_raw(e_idx).enc);
        let mut codes: &[u8] = &[];
        let mut scales: &[u8] = &[];
        let mut scale_cols = 0usize;
        for p in 0..n_planes as usize {
            let pl = rad.plane_raw(plane_first + p as u64);
            let bytes = rad.plane_bytes(pl).expect("plane bytes");
            match plane_role(&enc.plane[p]) {
                "codes" => codes = bytes,
                "scale" => {
                    scales = bytes;
                    // block=[1,128]: one BF16 scale per (row, 128-col group).
                    scale_cols = cols / 128;
                }
                _ => {}
            }
        }
        assert_eq!(codes.len(), rows * cols, "{name}: codes plane size");
        assert!(
            scales.len() >= rows * scale_cols * 2,
            "{name}: scale plane size"
        );
        let mut out = vec![0.0f32; rows * cols];
        for j in 0..rows {
            for g in 0..scale_cols {
                let s = decode_bf16_to_f32(u16::from_le_bytes([
                    scales[(j * scale_cols + g) * 2],
                    scales[(j * scale_cols + g) * 2 + 1],
                ]));
                let mut buf = [0.0f32; 128];
                for d in 0..128 {
                    let code = codes[j * cols + g * 128 + d] as i8 as i32;
                    buf[d] = code as f32 * s;
                }
                fwht_128_inplace(&mut buf);
                out[j * cols + g * 128..j * cols + (g + 1) * 128].copy_from_slice(&buf);
            }
        }
        out
    }

    pub fn n_rows(&self) -> u64 {
        self.gatherer.n_rows()
    }

    /// Delegates to [`PleNgramGatherer::ngram_ids`] — the single source of
    /// the hash math (Wave 27A).
    pub fn ngram_ids(&self, tok: i64, window: &[i64; PLE_NGRAM - 1]) -> [i64; PLE_HEADS] {
        self.gatherer.ngram_ids(tok, window)
    }

    /// Delegates to [`PleNgramGatherer::gather`] — the single source of the
    /// E4M3 table gather (Wave 27A).
    pub fn gather(&self, ids: &[i64; PLE_HEADS], out: &mut [f32; PLE_EMBED_DIM]) {
        self.gatherer.gather(ids, out)
    }

    /// One PLE step for `tokens` (a prefill chunk or one decode token) against
    /// `q` — the incoming wide residual `[T][PLE_HN]` — updating `state` and
    /// returning the injection `out = gv + silu(conv(gvn))` as `[T][PLE_HN]` f32.
    ///
    /// Exact order per token: gather -> key/value projections -> grouped
    /// RMSNorm gate (double-accumulated dots, BF16 rounding at every stored
    /// seam) -> signed-sqrt gate -> sigmoid -> `gv = g * v` -> `gvn` norm ->
    /// dilated causal conv (width 4, dilation 3, 9-slot history) -> `out`.
    pub fn step(
        &self,
        state: &mut PleState,
        tokens: &[i64],
        q: &[f32], // [T][PLE_HN]
        out: &mut [f32], // [T][PLE_HN]
    ) {
        let t_len = tokens.len();
        assert_eq!(q.len(), t_len * PLE_HN);
        assert_eq!(out.len(), t_len * PLE_HN);
        assert!(t_len <= PLE_HIST + 1, "step longer than the conv window");

        let mut e = [0.0f32; PLE_EMBED_DIM];
        let mut k = vec![0.0f32; PLE_HN];
        let mut v = vec![0.0f32; PLE_N_EMBD];
        // gvn rows for this step's conv taps: the current row plus the carried
        // history. `hist[c]` indexes state.conv as [hist_slot][channel].
        let mut gvn_rows: Vec<Vec<f32>> = Vec::with_capacity(t_len);
        let mut gv_rows: Vec<Vec<f32>> = Vec::with_capacity(t_len);

        for (t, &tok) in tokens.iter().enumerate() {
            // ---- ids: window = committed predecessors (newest last). ----
            let ids = self.ngram_ids(tok, &state.ids);
            // ---- gather + projections (BF16 seams). ----
            self.gather(&ids, &mut e);
            for j in 0..PLE_HN {
                let row = &self.key_w[j * PLE_EMBED_DIM..(j + 1) * PLE_EMBED_DIM];
                let mut acc = 0.0f64;
                for d in 0..PLE_EMBED_DIM {
                    acc += f64::from(e[d]) * f64::from(row[d]);
                }
                k[j] = bf16_round(acc as f32);
            }
            for j in 0..PLE_N_EMBD {
                let row = &self.value_w[j * PLE_EMBED_DIM..(j + 1) * PLE_EMBED_DIM];
                let mut acc = 0.0f64;
                for d in 0..PLE_EMBED_DIM {
                    acc += f64::from(e[d]) * f64::from(row[d]);
                }
                v[j] = bf16_round(acc as f32);
            }

            // ---- ple_gate, per hyper-connection stream. ----
            let qrow = &q[t * PLE_HN..(t + 1) * PLE_HN];
            let mut gv = vec![0.0f32; PLE_HN];
            for c in 0..PLE_HC {
                let base = c * PLE_N_EMBD;
                let rk = group_rsqrt(&k[base..base + PLE_N_EMBD]);
                let rq = group_rsqrt(&qrow[base..base + PLE_N_EMBD]);
                let mut dot = 0.0f64;
                for d in 0..PLE_N_EMBD {
                    let j = base + d;
                    let kk = bf16_round(k[j] * rk * (self.norm_key[j] + PLE_WADD));
                    let qq = bf16_round(qrow[j] * rq * (self.norm_query[j] + PLE_WADD));
                    dot += f64::from(kk) * f64::from(qq);
                }
                let mut s = (dot / (PLE_N_EMBD as f64).sqrt()) as f32;
                // Signed square root: clamp the magnitude, sign from the original,
                // sign(0) = 0 (torch order).
                let mag = s.abs().max(PLE_GATE_EPS).sqrt();
                s = if s > 0.0 { mag } else if s < 0.0 { -mag } else { 0.0 };
                let g = 1.0f32 / (1.0f32 + (-s).exp());
                for d in 0..PLE_N_EMBD {
                    gv[base + d] = bf16_round(g * v[d]);
                }
            }
            // gvn: the third norm reads gv back (norm of the stored bytes).
            let mut gvn = vec![0.0f32; PLE_HN];
            for c in 0..PLE_HC {
                let base = c * PLE_N_EMBD;
                let r = group_rsqrt(&gv[base..base + PLE_N_EMBD]);
                for d in 0..PLE_N_EMBD {
                    let j = base + d;
                    gvn[j] = bf16_round(gv[j] * r * (self.norm_conv[j] + PLE_WADD));
                }
            }
            gvn_rows.push(gvn);
            gv_rows.push(gv);

            // ---- ple_conv: out = gv + silu(dilated causal conv(gvn)). ----
            // Taps at call-relative positions t-9, t-6, t-3, t (dilation 3,
            // width 4). Position t is this token's own gvn row. Positions
            // [0, t) are this call's earlier gvn rows; positions < 0 are the
            // pre-call carried history. The write-back below shifts state.conv
            // once per committed token, so after t commits row i holds call-
            // relative position i - PLE_HIST + t: a tap at position p reads
            // row p - t + PLE_HIST (pre-call rows: p < 0 -> row p + 9 - t is
            // still inside the vector because the pre-call window occupies the
            // low rows; p >= 0 reads the call's own gvn_rows).
            let orow = &mut out[t * PLE_HN..(t + 1) * PLE_HN];
            for ch in 0..PLE_HN {
                let mut acc = 0.0f32;
                for j in 0..PLE_CONV_WIDTH {
                    let src = (t as i64) - (PLE_HIST as i64) + (j as i64) * (PLE_DILATION as i64);
                    let x = if src >= 0 {
                        // Positions [0, t): this call's earlier gvn rows.
                        // Position t: the current row (gvn_rows[t]).
                        gvn_rows[src as usize][ch]
                    } else {
                        // Pre-call history. The write-back shifts state.conv
                        // once per committed token, so after t commits row i
                        // holds call-relative position i - PLE_HIST + t; a tap
                        // at position src therefore reads row src + PLE_HIST - t
                        // (in [0, PLE_HIST) because src >= t - PLE_HIST).
                        state.conv[((src + PLE_HIST as i64 - t as i64) as usize) * PLE_HN + ch]
                    };
                    acc += x * self.conv1d[ch * PLE_CONV_WIDTH + j];
                }
                let silu = acc / (1.0f32 + (-acc).exp());
                orow[ch] = bf16_round(gv_rows[t][ch] + silu);
            }

            // ---- state write-back (the all-committed layout; single-token steps
            // agree with the decode layout). window[0] = newest committed id. ----
            state.ids = [tok, state.ids[0]];
            // shift the conv history down by one gvn row, append this row
            // (copy_within is the memmove: overlapping ranges are safe).
            state.conv.copy_within(PLE_HN..PLE_HN * PLE_HIST, 0);
            state.conv[(PLE_HIST - 1) * PLE_HN..PLE_HIST * PLE_HN]
                .copy_from_slice(&gvn_rows[t]);
        }
    }
}

/// Reciprocal RMS in double over one
/// `n`-wide stream, `1 / sqrt(acc / n + eps)`.
fn group_rsqrt(x: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for &v in x {
        acc += f64::from(v) * f64::from(v);
    }
    (1.0 / (acc / x.len() as f64 + f64::from(PLE_EPS)).sqrt()) as f32
}

/// BF16 round-to-nearest-even, the `ferrite_f32_to_bf16` twin (every
/// activation buffer here is BF16).
pub fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let rounding = 0x7FFFu32 + ((bits >> 16) & 1u32);
    f32::from_bits((bits + rounding) >> 16 << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_matches_known_values() {
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(bf16_round(-1.75), -1.75);
        // 1.0000000100 -> rounds to 1.0; 1.0078126 (midpoint-ish) stays > 1.
        assert_eq!(bf16_round(1.0 + 1e-9), 1.0);
    }

    #[test]
    fn group_rsqrt_unit_inputs() {
        let x = vec![1.0f32; 2048];
        let rx = group_rsqrt(&x);
        assert!((rx - 1.0).abs() < 1e-6, "group_rsqrt([1;2048]) = {rx:?}");
        let z = vec![0.5f32; 4];
        let rz = group_rsqrt(&z);
        // 1/sqrt(0.25 + 1e-6) ~ 1.999996
        assert!((rz - 2.0).abs() < 1e-5, "group_rsqrt([0.5;4]) = {rz:?}");
    }

    #[test]
    fn constants_match_the_container() {
        assert_eq!(PLE_HN, 8192);
        assert_eq!(PLE_EMBED_DIM, 2048);
        assert_eq!(PLE_HIST, 9);
        assert_eq!(PLE_HEADS, 16);
    }

    #[test]
    fn f32_to_bf16_bits_matches_the_kernel_encoder() {
        // The ferrite_f32_to_bf16 twin: round-to-nearest-even, exact values
        // preserved, midpoints round to even.
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-1.75), 0xBFE0);
        assert_eq!(f32_to_bf16_bits(0.0), 0x0000);
        // 1.0 + 2^-8 is the BF16 midpoint between 1.0 and 1+2^-7 ->
        // ties-to-even rounds DOWN to 1.0 (even mantissa).
        assert_eq!(f32_to_bf16_bits(1.0 + 0.00390625), 0x3F80); // 2^-8
        // One ulp above the midpoint is exactly representable: 1 + 2^-7.
        assert_eq!(f32_to_bf16_bits(1.0 + 0.0078125), 0x3F81); // 2^-7
        // decode(encode(v)) == bf16_round(v) for a sweep of positives.
        for i in 0..1000u32 {
            let v = 1.0 + i as f32 * 0.001;
            let bits = f32_to_bf16_bits(v);
            let back = f32::from_bits((bits as u32) << 16);
            assert_eq!(back, bf16_round(v), "v = {v}");
        }
    }

    fn ref_gather_tokens_bf16(
        table: &[u8],
        table_scale: f32,
        n_rows: u64,
        mult: &[i64; PLE_NGRAM],
        vocab_sizes: &[i64; PLE_HEADS],
        offsets: &[i64; PLE_HEADS],
        state: &mut PleState,
        tokens: &[i64],
    ) -> Vec<u16> {
        let mut out = vec![0u16; tokens.len() * PLE_EMBED_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let sh0 = tok;
            let sh1 = state.ids[0];
            let sh2 = if sh1 == PLE_EOS { PLE_EOS } else { state.ids[1] };
            let mixed2 = sh0.wrapping_mul(mult[0]) ^ sh1.wrapping_mul(mult[1]);
            let mixed3 = mixed2 ^ sh2.wrapping_mul(mult[2]);
            for h in 0..PLE_HEADS {
                let mixed = if h < PLE_HEADS_PER_NGRAM { mixed2 } else { mixed3 };
                let id = mixed % vocab_sizes[h] + offsets[h];
                let row = (id.max(0) as u64) % n_rows;
                let base = row as usize * PLE_HEAD_DIM;
                for d in 0..PLE_HEAD_DIM {
                    let v = decode_e4m3_to_f32(table[base + d]) * table_scale;
                    out[t * PLE_EMBED_DIM + h * PLE_HEAD_DIM + d] =
                        f32_to_bf16_bits(bf16_round(v));
                }
            }
            state.ids = [tok, state.ids[0]];
        }
        out
    }

    #[test]
    fn gather_tokens_bf16_lut_bit_exact_across_all_e4m3_bytes() {
        // Table 1: 2 rows containing every byte 0..=255 explicitly so all
        // 256 E4M3 codes are exercised in gathered outputs.
        let mut table_256 = vec![0u8; 2 * PLE_HEAD_DIM];
        for b in 0..256usize {
            table_256[b] = b as u8;
        }
        let mult = [131i64, 977, 4099];
        let vocab_sizes_2 = [2i64; PLE_HEADS];
        let offsets = [0i64; PLE_HEADS];
        let table_scale = 0.3125f32;
        let gatherer_256 = PleNgramGatherer::from_parts(
            &table_256,
            table_scale,
            2,
            mult,
            vocab_sizes_2,
            offsets,
        );

        // Verify LUT entries across all 256 byte values against scalar formula.
        for b in 0..256usize {
            let expected_f32 = bf16_round(decode_e4m3_to_f32(b as u8) * table_scale);
            let expected_bf16 = f32_to_bf16_bits(expected_f32);
            assert_eq!(
                gatherer_256.e4m3_to_f32_lut[b].to_bits(),
                expected_f32.to_bits(),
                "f32 LUT mismatch at byte {b:#04x}"
            );
            assert_eq!(
                gatherer_256.e4m3_to_bf16_lut[b], expected_bf16,
                "bf16 LUT mismatch at byte {b:#04x}"
            );
        }

        // Verify all 256 E4M3 bytes are visited across T = 1, 8, 40 on table_256,
        // and that serial + bounded produce 0 u16 diffs vs scalar reference.
        let tokens_40: Vec<i64> = (0..40).map(|i| 100 + i * 7 + (i % 3)).collect();
        for &t_len in &[1usize, 8, 40] {
            let toks = &tokens_40[..t_len];
            let init = PleState {
                ids: [17, 29],
                conv: Vec::new(),
            };
            let mut ref_state = init.clone();
            let expected = ref_gather_tokens_bf16(
                &table_256,
                table_scale,
                2,
                &mult,
                &vocab_sizes_2,
                &offsets,
                &mut ref_state,
                toks,
            );

            let mut serial_state = init.clone();
            let mut serial_out = vec![0u16; t_len * PLE_EMBED_DIM];
            gatherer_256.gather_tokens_bf16_serial(&mut serial_state, toks, &mut serial_out);
            assert_eq!(serial_state.ids, ref_state.ids);
            let serial_diffs = serial_out
                .iter()
                .zip(expected.iter())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(serial_diffs, 0, "serial diffs for T={t_len}");

            for &threads in &[1usize, 4, 8] {
                let mut bounded_state = init.clone();
                let mut bounded_out = vec![0u16; t_len * PLE_EMBED_DIM];
                gatherer_256.gather_tokens_bf16_bounded(
                    &mut bounded_state,
                    toks,
                    &mut bounded_out,
                    threads,
                );
                assert_eq!(bounded_state.ids, ref_state.ids);
                let bounded_diffs = bounded_out
                    .iter()
                    .zip(expected.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    bounded_diffs, 0,
                    "bounded(threads={threads}) diffs for T={t_len}"
                );
            }
        }

        // Table 2: multi-row (37 rows) with cold EOS state, non-zero offsets,
        // and non-power-of-two vocab sizes; confirm all 256 byte values hit.
        let n_rows = 37u64;
        let mut table = vec![0u8; n_rows as usize * PLE_HEAD_DIM];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = ((i * 29 + 13) & 0xFF) as u8;
        }
        let vocab_sizes = [
            17i64, 19, 23, 29, 31, 37, 13, 11, 17, 19, 23, 29, 31, 37, 13, 11,
        ];
        let offsets = [0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let scale_multi = decode_bf16_to_f32(0x3D85); // odd fractional BF16 scale
        let gatherer = PleNgramGatherer::from_parts(
            &table,
            scale_multi,
            n_rows,
            mult,
            vocab_sizes,
            offsets,
        );

        let mut seen = [false; 256];
        for (t, &tok) in tokens_40.iter().enumerate() {
            let mut st = PleState::cold();
            if t > 0 {
                st.ids = [tokens_40[t - 1], if t > 1 { tokens_40[t - 2] } else { PLE_EOS }];
            }
            let ids = gatherer.ngram_ids(tok, &st.ids);
            for &id in &ids {
                let row = (id.max(0) as u64) % n_rows;
                let base = row as usize * PLE_HEAD_DIM;
                for &b in &table[base..base + PLE_HEAD_DIM] {
                    seen[b as usize] = true;
                }
            }
        }
        assert!(seen.iter().all(|&x| x), "expected all 256 E4M3 bytes visited");

        for &t_len in &[1usize, 8, 40] {
            let toks = &tokens_40[..t_len];
            let init = PleState::cold();
            let mut ref_state = init.clone();
            let expected = ref_gather_tokens_bf16(
                &table,
                scale_multi,
                n_rows,
                &mult,
                &vocab_sizes,
                &offsets,
                &mut ref_state,
                toks,
            );

            let mut serial_state = init.clone();
            let mut serial_out = vec![0u16; t_len * PLE_EMBED_DIM];
            gatherer.gather_tokens_bf16_serial(&mut serial_state, toks, &mut serial_out);
            assert_eq!(serial_state.ids, ref_state.ids);
            assert_eq!(serial_out, expected, "multi-row serial mismatch T={t_len}");

            let mut bounded_state = init.clone();
            let mut bounded_out = vec![0u16; t_len * PLE_EMBED_DIM];
            gatherer.gather_tokens_bf16_bounded(&mut bounded_state, toks, &mut bounded_out, 6);
            assert_eq!(bounded_state.ids, ref_state.ids);
            assert_eq!(bounded_out, expected, "multi-row bounded mismatch T={t_len}");
        }
    }

    #[test]
    fn mem_available_bytes_parses_proc_meminfo_and_handles_missing_fields() {
        let sample = "MemTotal:       131072000 kB\nMemAvailable:   67108864 kB\nBuffers: 1024 kB\n";
        assert_eq!(
            parse_meminfo_available_bytes(sample),
            Some(67_108_864u64 * 1024)
        );
        assert_eq!(parse_meminfo_available_bytes("MemTotal: 1024 kB\n"), None);
        assert_eq!(parse_meminfo_available_bytes("MemAvailable: nope kB\n"), None);

        #[cfg(target_os = "linux")]
        {
            let avail = mem_available_bytes().expect("/proc/meminfo MemAvailable readable");
            assert!(avail > 0, "MemAvailable should be > 0, got {avail}");
        }
    }

    #[test]
    fn prefault_plane_opts_respects_allow_mlock_and_captures_rlimit() {
        // Empty slice with allow_mlock = false / true.
        let rep_empty_no = prefault_plane_opts(&[], 1, false);
        assert_eq!(rep_empty_no.bytes, 0);
        assert!(!rep_empty_no.mlocked);
        assert_eq!(rep_empty_no.mlock_errno, None);
        assert_eq!(rep_empty_no.rlimit_memlock_bytes, None);

        let rep_empty_yes = prefault_plane_opts(&[], 1, true);
        assert_eq!(rep_empty_yes.bytes, 0);
        assert!(!rep_empty_yes.mlocked);
        assert_eq!(rep_empty_yes.mlock_errno, None);
        assert!(rep_empty_yes.rlimit_memlock_bytes.is_some());

        // Allocate a buffer large enough to hold a page-aligned 4-page slice so
        // madvise(MADV_WILLNEED) receives a 4 KiB-aligned pointer.
        let backing = vec![0x5Au8; 6 * 4096];
        let base_addr = backing.as_ptr() as usize;
        let aligned_off = (4096 - (base_addr % 4096)) % 4096;
        let slice = &backing[aligned_off..aligned_off + 4 * 4096];

        // allow_mlock = false skips getrlimit + mlock cleanly.
        let rep_no_mlock = prefault_plane_opts(slice, 2, false);
        assert_eq!(rep_no_mlock.bytes, 4 * 4096);
        assert!(!rep_no_mlock.mlocked);
        assert_eq!(rep_no_mlock.mlock_errno, None);
        assert_eq!(rep_no_mlock.rlimit_memlock_bytes, None);

        // allow_mlock = true queries RLIMIT_MEMLOCK and either pins or captures errno.
        let rep_mlock = prefault_plane_opts(slice, 2, true);
        assert_eq!(rep_mlock.bytes, 4 * 4096);
        assert!(rep_mlock.rlimit_memlock_bytes.is_some());
        if rep_mlock.mlocked {
            assert_eq!(rep_mlock.mlock_errno, None);
            unsafe {
                libc::munlock(slice.as_ptr().cast::<libc::c_void>(), slice.len());
            }
        } else {
            assert!(rep_mlock.mlock_errno.is_some());
        }

        // Wrapper prefault_plane delegates with allow_mlock = true.
        let rep_default = prefault_plane(slice, 1);
        assert_eq!(rep_default.bytes, 4 * 4096);
        assert!(rep_default.rlimit_memlock_bytes.is_some());
        if rep_default.mlocked {
            unsafe {
                libc::munlock(slice.as_ptr().cast::<libc::c_void>(), slice.len());
            }
        }
        drop(backing);
    }
}