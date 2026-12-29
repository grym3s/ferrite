//! Module #3B: Dual-Node 30.9 Gbps TB4 Activation-Shipped Hybrid MoE Fabric.
//!
//! Connects two Strix Halo + R9700 nodes (`master` 10.42.0.2 <-> `magnus` 10.42.0.1)
//! over unlocked 30.9 Gbps (`3.60 GiB/s`) Thunderbolt 4 so `256 GiB` of combined
//! LPDDR5X cold MoE experts (`200B-400B` Q4 LUT parameters) execute in parallel
//! across all 32 Zen 5 `AVX-512 VPERMB+VNNI` cores by shipping ONLY `4 KiB`
//! quantized activations (`x_in`) and returning ONLY `16 KiB` outputs (`y_out`)
//! — `614x` less wire traffic than streaming `12 MiB` expert weights.
//!
//! Uses an adaptive spin-then-park 16-core worker pool: zero futex overhead during
//! active MoE bursts (`50 ms` hot spin window) and `0.0%` CPU when idle.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::hybrid_moe_zen5::{
    HYBRID_EXPERT_BYTES, HYBRID_MOE_H, HYBRID_MOE_I, HYBRID_W_GATE_BYTES, HYBRID_W_UP_BYTES,
    lut4_dot_fast, swiglu_quant_i8,
};

pub const TB4_MOE_DEFAULT_ADDR: &str = "10.42.0.1:15264";
pub const TB4_MOE_UDP_DEFAULT_ADDR: &str = "10.42.0.1:15265";
pub const TB4_MOE_OP_PING: u32 = 0;
pub const TB4_MOE_OP_EVAL: u32 = 1;

#[cfg(target_os = "linux")]
fn set_busy_poll(fd: libc::c_int, us: libc::c_int) {
    unsafe {
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_BUSY_POLL,
            (&us as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        let sz: libc::c_int = 4 * 1024 * 1024;
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            (&sz as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            (&sz as *const libc::c_int).cast(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

/// Deterministic synthetic 4-bit LUT expert pool generator for cross-node parity verification.
pub fn fill_deterministic_expert_pool(n_experts: usize, seed_offset: u64) -> Vec<u8> {
    let total = n_experts * HYBRID_EXPERT_BYTES;
    let mut pool = vec![0u8; total];
    #[cfg(target_os = "linux")]
    unsafe {
        let base = (pool.as_ptr() as usize) & !4095usize;
        let len = total + ((pool.as_ptr() as usize) - base);
        let _ = libc::madvise(base as *mut libc::c_void, len, libc::MADV_HUGEPAGE);
    }
    // Fast deterministic SplitMix64 fill per 8 bytes (unique per expert & offset)
    for (ei, chunk) in pool.chunks_exact_mut(HYBRID_EXPERT_BYTES).enumerate() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64
            .wrapping_mul((ei as u64).wrapping_add(seed_offset).wrapping_add(1));
        for w in chunk.chunks_exact_mut(8) {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            w.copy_from_slice(&z.to_le_bytes());
        }
    }
    pool
}

#[repr(align(64))]
struct WorkerScratch {
    x_even: [i8; HYBRID_MOE_H / 2],
    x_odd: [i8; HYBRID_MOE_H / 2],
    m_even: [i8; HYBRID_MOE_I / 2],
    m_odd: [i8; HYBRID_MOE_I / 2],
    y_out: [f32; HYBRID_MOE_H],
}

struct PoolShared {
    pool_ptr: *const u8,
    n_experts: usize,
    n_threads: usize,
    scratch: *mut WorkerScratch,
    sum_x: AtomicU32,
    sum_m: AtomicU32,
    cur_expert: AtomicU32,
    phase_id: AtomicU32,
    phase_gen: AtomicU32,
    done_cnt: AtomicU32,
    stop: AtomicBool,
    park_mu: Mutex<u32>,
    park_cv: Condvar,
}

unsafe impl Send for PoolShared {}
unsafe impl Sync for PoolShared {}

/// Adaptive spin-then-park multi-core Zen 5 `AVX-512 VPERMB+VNNI` cold-MoE executor.
/// Spins for `50 ms` between bursts for sub-250 us latency, then parks at `0%` CPU.
pub struct AdaptiveZen5MoePool {
    _pool_owner: Vec<u8>,
    _scratch_owner: Box<WorkerScratch>,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl AdaptiveZen5MoePool {
    pub fn new(pool: Vec<u8>, n_threads: usize) -> Self {
        let n_experts = pool.len() / HYBRID_EXPERT_BYTES;
        assert!(n_experts > 0 && pool.len() == n_experts * HYBRID_EXPERT_BYTES);
        let n_threads = n_threads.clamp(1, 16);
        assert!(HYBRID_MOE_I % n_threads == 0 && HYBRID_MOE_H % n_threads == 0);

        let mut scratch_owner = Box::new(WorkerScratch {
            x_even: [0; HYBRID_MOE_H / 2],
            x_odd: [0; HYBRID_MOE_H / 2],
            m_even: [0; HYBRID_MOE_I / 2],
            m_odd: [0; HYBRID_MOE_I / 2],
            y_out: [0.0; HYBRID_MOE_H],
        });
        let shared = Arc::new(PoolShared {
            pool_ptr: pool.as_ptr(),
            n_experts,
            n_threads,
            scratch: &mut *scratch_owner as *mut WorkerScratch,
            sum_x: AtomicU32::new(0),
            sum_m: AtomicU32::new(0),
            cur_expert: AtomicU32::new(0),
            phase_id: AtomicU32::new(0),
            phase_gen: AtomicU32::new(0),
            done_cnt: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            park_mu: Mutex::new(0),
            park_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let st = Arc::clone(&shared);
            workers.push(thread::spawn(move || {
                let mut my_gen = 0u32;
                let mut last_active = Instant::now();
                loop {
                    if st.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let g = st.phase_gen.load(Ordering::Acquire);
                    if g == my_gen {
                        if last_active.elapsed() < Duration::from_millis(50) {
                            std::hint::spin_loop();
                        } else {
                            let mut guard = st.park_mu.lock().unwrap();
                            while *guard == my_gen && !st.stop.load(Ordering::Relaxed) {
                                guard = st.park_cv.wait(guard).unwrap();
                            }
                            last_active = Instant::now();
                        }
                        continue;
                    }
                    my_gen = g;
                    last_active = Instant::now();
                    Self::run_slice(&st, tid);
                    st.done_cnt.fetch_add(1, Ordering::Release);
                }
            }));
        }

        Self {
            _pool_owner: pool,
            _scratch_owner: scratch_owner,
            shared,
            workers,
        }
    }

    pub fn n_experts(&self) -> usize {
        self.shared.n_experts
    }

    pub fn n_threads(&self) -> usize {
        self.shared.n_threads
    }

    fn run_slice(st: &PoolShared, tid: usize) {
        let ph = st.phase_id.load(Ordering::Relaxed);
        let ex = (st.cur_expert.load(Ordering::Relaxed) as usize) % st.n_experts;
        let eb = unsafe {
            std::slice::from_raw_parts(
                st.pool_ptr.add(ex * HYBRID_EXPERT_BYTES),
                HYBRID_EXPERT_BYTES,
            )
        };
        let sp = st.scratch;
        if ph == 1 {
            let wg = &eb[..HYBRID_W_GATE_BYTES];
            let wu = &eb[HYBRID_W_GATE_BYTES..HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES];
            let sum_x = st.sum_x.load(Ordering::Relaxed) as i32;
            let rows_per = HYBRID_MOE_I / st.n_threads;
            let r0 = rows_per * tid;
            let r1 = r0 + rows_per;
            let (xe, xo, me, mo) = unsafe {
                (
                    std::slice::from_raw_parts(
                        std::ptr::addr_of!((*sp).x_even).cast::<i8>(),
                        HYBRID_MOE_H / 2,
                    ),
                    std::slice::from_raw_parts(
                        std::ptr::addr_of!((*sp).x_odd).cast::<i8>(),
                        HYBRID_MOE_H / 2,
                    ),
                    std::ptr::addr_of_mut!((*sp).m_even).cast::<i8>(),
                    std::ptr::addr_of_mut!((*sp).m_odd).cast::<i8>(),
                )
            };
            let stride = HYBRID_MOE_H / 2;
            let mut local_sum = 0i32;
            for r in r0..r1 {
                let off = r * stride;
                let ag = lut4_dot_fast(&wg[off..off + stride], xe, xo, sum_x);
                let au = lut4_dot_fast(&wu[off..off + stride], xe, xo, sum_x);
                let mq = swiglu_quant_i8(ag, au);
                local_sum += mq as i32;
                unsafe {
                    if (r & 1) == 0 {
                        me.add(r >> 1).write(mq);
                    } else {
                        mo.add(r >> 1).write(mq);
                    }
                }
            }
            st.sum_m.fetch_add(local_sum as u32, Ordering::Relaxed);
        } else if ph == 2 {
            let wd = &eb[HYBRID_W_GATE_BYTES + HYBRID_W_UP_BYTES..];
            let sum_m = st.sum_m.load(Ordering::Relaxed) as i32;
            let rows_per = HYBRID_MOE_H / st.n_threads;
            let r0 = rows_per * tid;
            let r1 = r0 + rows_per;
            let (me, mo, yout) = unsafe {
                (
                    std::slice::from_raw_parts(
                        std::ptr::addr_of!((*sp).m_even).cast::<i8>(),
                        HYBRID_MOE_I / 2,
                    ),
                    std::slice::from_raw_parts(
                        std::ptr::addr_of!((*sp).m_odd).cast::<i8>(),
                        HYBRID_MOE_I / 2,
                    ),
                    std::ptr::addr_of_mut!((*sp).y_out).cast::<f32>(),
                )
            };
            let stride = HYBRID_MOE_I / 2;
            let scale = 1.0e-5_f32;
            for r in r0..r1 {
                let off = r * stride;
                let ad = lut4_dot_fast(&wd[off..off + stride], me, mo, sum_m);
                unsafe {
                    yout.add(r).write((ad as f32) * scale);
                }
            }
        }
    }

    fn dispatch_phase(&self, phase: u32) {
        let st = &self.shared;
        st.done_cnt.store(0, Ordering::Relaxed);
        st.phase_id.store(phase, Ordering::Relaxed);
        let next_gen = st.phase_gen.fetch_add(1, Ordering::Release).wrapping_add(1);
        if st.n_threads > 1 {
            let mut g = st.park_mu.lock().unwrap();
            *g = next_gen;
            st.park_cv.notify_all();
        }
        Self::run_slice(st, 0);
        let need = (st.n_threads - 1) as u32;
        while st.done_cnt.load(Ordering::Acquire) < need {
            std::hint::spin_loop();
        }
    }

    /// Evaluate one `12 MiB` cold 4-bit LUT SwiGLU expert bit-exactly. Returns `(y_out, cpu_us_x10)`.
    pub fn eval_expert(
        &self,
        expert_idx: usize,
        x_in: &[i8; HYBRID_MOE_H],
    ) -> ([f32; HYBRID_MOE_H], u32) {
        let t0 = Instant::now();
        let st = &self.shared;
        let sp = st.scratch;
        let mut sum_x = 0i32;
        unsafe {
            let xe = std::ptr::addr_of_mut!((*sp).x_even).cast::<i8>();
            let xo = std::ptr::addr_of_mut!((*sp).x_odd).cast::<i8>();
            for i in 0..(HYBRID_MOE_H / 2) {
                let a = x_in[i * 2];
                let b = x_in[i * 2 + 1];
                xe.add(i).write(a);
                xo.add(i).write(b);
                sum_x += (a as i32) + (b as i32);
            }
        }
        st.sum_x.store(sum_x as u32, Ordering::Relaxed);
        st.sum_m.store(0, Ordering::Relaxed);
        st.cur_expert.store(expert_idx as u32, Ordering::Relaxed);
        self.dispatch_phase(1);
        self.dispatch_phase(2);
        let y_out = unsafe { (*sp).y_out };
        let us_x10 = (t0.elapsed().as_nanos() / 100) as u32;
        (y_out, us_x10)
    }
}

impl Drop for AdaptiveZen5MoePool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        {
            let mut g = self.shared.park_mu.lock().unwrap();
            *g = g.wrapping_add(1);
            self.shared.park_cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Serve remote cold-MoE activations over 30.9 Gbps TB4 TCP.
pub fn serve_tb4_cold_moe_worker(
    bind_addr: &str,
    pool: Arc<Mutex<AdaptiveZen5MoePool>>,
) -> io::Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let (n_ex, n_th) = {
        let p = pool.lock().unwrap();
        (p.n_experts(), p.n_threads())
    };
    eprintln!(
        "ferrite-moe-worker: listening on {bind_addr} ({n_ex} cold 12-MiB LUT4 experts = {} MiB LPDDR5X, {n_th} Zen 5 AVX-512 cores)",
        n_ex * 12
    );
    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        let _ = stream.set_nodelay(true);
        let pool_ref = Arc::clone(&pool);
        thread::spawn(move || {
            let mut hdr = [0u8; 8];
            let mut x_raw = [0u8; HYBRID_MOE_H];
            let mut y_raw = [0u8; HYBRID_MOE_H * 4];
            loop {
                if stream.read_exact(&mut hdr).is_err() {
                    break;
                }
                let op = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                let arg = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                if op == TB4_MOE_OP_PING {
                    let p = pool_ref.lock().unwrap();
                    let mut resp = [0u8; 12];
                    resp[0..4].copy_from_slice(&0u32.to_le_bytes());
                    resp[4..8].copy_from_slice(&(p.n_experts() as u32).to_le_bytes());
                    resp[8..12].copy_from_slice(&(p.n_threads() as u32).to_le_bytes());
                    if stream.write_all(&resp).is_err() {
                        break;
                    }
                } else if op == TB4_MOE_OP_EVAL {
                    if stream.read_exact(&mut x_raw).is_err() {
                        break;
                    }
                    let mut x_i8 = [0i8; HYBRID_MOE_H];
                    for (dst, &src) in x_i8.iter_mut().zip(x_raw.iter()) {
                        *dst = src as i8;
                    }
                    let (y_out, us_x10) = {
                        let p = pool_ref.lock().unwrap();
                        p.eval_expert(arg as usize, &x_i8)
                    };
                    for (dst, &val) in y_raw.chunks_exact_mut(4).zip(y_out.iter()) {
                        dst.copy_from_slice(&val.to_le_bytes());
                    }
                    let mut rhdr = [0u8; 8];
                    rhdr[0..4].copy_from_slice(&0u32.to_le_bytes());
                    rhdr[4..8].copy_from_slice(&us_x10.to_le_bytes());
                    if stream.write_all(&rhdr).is_err() || stream.write_all(&y_raw).is_err() {
                        break;
                    }
                } else {
                    break;
                }
            }
        });
    }
    Ok(())
}

/// Persistent `TCP_NODELAY` client shipping 4 KiB activations to `magnus` over 30.9 Gbps TB4.
pub struct Tb4ColdMoeClient {
    stream: TcpStream,
    x_buf: [u8; 8 + HYBRID_MOE_H],
    y_buf: [u8; 8 + HYBRID_MOE_H * 4],
}

impl Tb4ColdMoeClient {
    pub fn connect<A: ToSocketAddrs>(addr: A) -> io::Result<Self> {
        let stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(5)))?;
        stream.set_write_timeout(Some(Duration::from_secs(5)))?;
        Ok(Self {
            stream,
            x_buf: [0u8; 8 + HYBRID_MOE_H],
            y_buf: [0u8; 8 + HYBRID_MOE_H * 4],
        })
    }

    pub fn ping(&mut self) -> io::Result<(u32, u32)> {
        let mut req = [0u8; 8];
        req[0..4].copy_from_slice(&TB4_MOE_OP_PING.to_le_bytes());
        self.stream.write_all(&req)?;
        let mut resp = [0u8; 12];
        self.stream.read_exact(&mut resp)?;
        let status = u32::from_le_bytes(resp[0..4].try_into().unwrap());
        if status != 0 {
            return Err(io::Error::other(format!("tb4 moe ping status={status}")));
        }
        Ok((
            u32::from_le_bytes(resp[4..8].try_into().unwrap()),
            u32::from_le_bytes(resp[8..12].try_into().unwrap()),
        ))
    }

    /// Ship `4 KiB` activation to remote node and receive `16 KiB` bit-exact SwiGLU output.
    /// Returns `(y_out, remote_cpu_us_x10)`.
    pub fn eval_remote_expert(
        &mut self,
        expert_idx: u32,
        x_in: &[i8; HYBRID_MOE_H],
    ) -> io::Result<([f32; HYBRID_MOE_H], u32)> {
        self.x_buf[0..4].copy_from_slice(&TB4_MOE_OP_EVAL.to_le_bytes());
        self.x_buf[4..8].copy_from_slice(&expert_idx.to_le_bytes());
        for (dst, &src) in self.x_buf[8..].iter_mut().zip(x_in.iter()) {
            *dst = src as u8;
        }
        self.stream.write_all(&self.x_buf)?;
        self.stream.read_exact(&mut self.y_buf)?;
        let status = u32::from_le_bytes(self.y_buf[0..4].try_into().unwrap());
        if status != 0 {
            return Err(io::Error::other(format!("tb4 moe eval status={status}")));
        }
        let remote_us_x10 = u32::from_le_bytes(self.y_buf[4..8].try_into().unwrap());
        let mut out = [0.0f32; HYBRID_MOE_H];
        for (dst, chunk) in out.iter_mut().zip(self.y_buf[8..].chunks_exact(4)) {
            *dst = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok((out, remote_us_x10))
    }
}

/// Serve single-datagram Jumbo-UDP (`mtu 65000`, `4,108 B` req -> `16,396 B` resp)
/// with `SO_BUSY_POLL` for ultra-low-RTT TB4 remote cold-MoE execution.
pub fn serve_tb4_cold_moe_udp_worker(
    bind_addr: &str,
    pool: Arc<Mutex<AdaptiveZen5MoePool>>,
) -> io::Result<()> {
    let sock = UdpSocket::bind(bind_addr)?;
    #[cfg(target_os = "linux")]
    set_busy_poll(sock.as_raw_fd(), 50);
    let (n_ex, n_th) = {
        let p = pool.lock().unwrap();
        (p.n_experts(), p.n_threads())
    };
    eprintln!(
        "ferrite-moe-worker (Jumbo-UDP): listening on {bind_addr} ({n_ex} cold experts, {n_th} Zen 5 cores, mtu 65000 single-datagram)"
    );
    let mut rx = [0u8; 12 + HYBRID_MOE_H];
    let mut tx = [0u8; 12 + HYBRID_MOE_H * 4];
    let mut x_i8 = [0i8; HYBRID_MOE_H];
    loop {
        let Ok((n, peer)) = sock.recv_from(&mut rx) else {
            continue;
        };
        if n < 12 {
            continue;
        }
        let seq = u32::from_le_bytes(rx[0..4].try_into().unwrap());
        let op = u32::from_le_bytes(rx[4..8].try_into().unwrap());
        let arg = u32::from_le_bytes(rx[8..12].try_into().unwrap());
        if op == TB4_MOE_OP_PING {
            let p = pool.lock().unwrap();
            let mut resp = [0u8; 16];
            resp[0..4].copy_from_slice(&seq.to_le_bytes());
            resp[4..8].copy_from_slice(&0u32.to_le_bytes());
            resp[8..12].copy_from_slice(&(p.n_experts() as u32).to_le_bytes());
            resp[12..16].copy_from_slice(&(p.n_threads() as u32).to_le_bytes());
            let _ = sock.send_to(&resp, peer);
        } else if op == TB4_MOE_OP_EVAL && n == 12 + HYBRID_MOE_H {
            for (dst, &src) in x_i8.iter_mut().zip(rx[12..].iter()) {
                *dst = src as i8;
            }
            let (y_out, us_x10) = {
                let p = pool.lock().unwrap();
                p.eval_expert(arg as usize, &x_i8)
            };
            tx[0..4].copy_from_slice(&seq.to_le_bytes());
            tx[4..8].copy_from_slice(&0u32.to_le_bytes());
            tx[8..12].copy_from_slice(&us_x10.to_le_bytes());
            for (dst, &val) in tx[12..].chunks_exact_mut(4).zip(y_out.iter()) {
                dst.copy_from_slice(&val.to_le_bytes());
            }
            let _ = sock.send_to(&tx, peer);
        }
    }
}

/// Single-datagram Jumbo-UDP (`mtu 65000`) client over point-to-point 30.9 Gbps TB4.
pub struct Tb4ColdMoeUdpClient {
    sock: UdpSocket,
    seq: u32,
    tx: [u8; 12 + HYBRID_MOE_H],
    rx: [u8; 12 + HYBRID_MOE_H * 4],
}

impl Tb4ColdMoeUdpClient {
    pub fn connect<A: ToSocketAddrs>(addr: A) -> io::Result<Self> {
        let sock = UdpSocket::bind("0.0.0.0:0")?;
        sock.connect(addr)?;
        sock.set_read_timeout(Some(Duration::from_millis(250)))?;
        #[cfg(target_os = "linux")]
        set_busy_poll(sock.as_raw_fd(), 50);
        Ok(Self {
            sock,
            seq: 1,
            tx: [0u8; 12 + HYBRID_MOE_H],
            rx: [0u8; 12 + HYBRID_MOE_H * 4],
        })
    }

    pub fn eval_remote_expert(
        &mut self,
        expert_idx: u32,
        x_in: &[i8; HYBRID_MOE_H],
    ) -> io::Result<([f32; HYBRID_MOE_H], u32)> {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        self.tx[0..4].copy_from_slice(&seq.to_le_bytes());
        self.tx[4..8].copy_from_slice(&TB4_MOE_OP_EVAL.to_le_bytes());
        self.tx[8..12].copy_from_slice(&expert_idx.to_le_bytes());
        for (dst, &src) in self.tx[12..].iter_mut().zip(x_in.iter()) {
            *dst = src as u8;
        }
        for _attempt in 0..3 {
            self.sock.send(&self.tx)?;
            match self.sock.recv(&mut self.rx) {
                Ok(n) if n == self.rx.len() => {
                    let rseq = u32::from_le_bytes(self.rx[0..4].try_into().unwrap());
                    let st = u32::from_le_bytes(self.rx[4..8].try_into().unwrap());
                    if rseq != seq || st != 0 {
                        continue;
                    }
                    let us_x10 = u32::from_le_bytes(self.rx[8..12].try_into().unwrap());
                    let mut out = [0.0f32; HYBRID_MOE_H];
                    for (dst, chunk) in out.iter_mut().zip(self.rx[12..].chunks_exact(4)) {
                        *dst = f32::from_le_bytes(chunk.try_into().unwrap());
                    }
                    return Ok((out, us_x10));
                }
                _ => continue,
            }
        }
        Err(io::Error::other(
            "tb4 jumbo-udp eval failed after 3 attempts",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid_moe_zen5::eval_cold_expert_single;

    #[test]
    fn adaptive_pool_matches_scalar_bit_exact() {
        let pool_bytes = fill_deterministic_expert_pool(2, 17);
        let mut x = [0i8; HYBRID_MOE_H];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i.wrapping_mul(37) % 121) as i32 - 60) as i8;
        }
        let ref_y = eval_cold_expert_single(&pool_bytes[HYBRID_EXPERT_BYTES..], &x);
        let pool = AdaptiveZen5MoePool::new(pool_bytes, 8);
        let (got_y, _) = pool.eval_expert(1, &x);
        let max_diff = ref_y
            .iter()
            .zip(got_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "expected bit-exact parity, got {max_diff}");
    }
}
