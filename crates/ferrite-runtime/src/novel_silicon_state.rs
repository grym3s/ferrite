//! Device-side RAII runtime states for all 5 novel AMD silicon modules wired
//! into [`crate::Gfx1201LiveBackend`] and `ferrited`:
//!
//! - Module #2 (`FERRITE_RT_QSA_BVH8=1`): [`RtQsaBvh8DeviceLayer`]
//! - Module #4A (`FERRITE_SWMMAC_24=fp8|int4`): [`Swmmac24ProjKind`], [`Swmmac24DeviceLayer`]
//! - Module #3 (`FERRITE_HYBRID_MOE_ZEN5=1`): [`HybridMoeZen5DeviceState`]
//! - Module #4B (`FERRITE_GPU_AQL_SELF_ENQUEUE=1`): [`GpuAutonomousAqlDeviceState`]
//! - Module #5 (`FERRITE_XDNA2_HIPPOCAMPUS=1`): [`Xdna2HippocampusDeviceState`]
//!
//! Every state struct stays unallocated (`None` / empty) when its opt-in flag is
//! disabled — preserving `0 B` overhead and bit-exact baseline behavior.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use ferrite_hal::aql_code::extract_gfx1201_code_object;
use ferrite_hal::hip_ffi::{HipRuntime, HipStreamGuard, PinnedHost, VramBuffer};
use ferrite_hal::hsa_aql::{
    HsaGpuDoorbellEndpoints, HsaKernelDescriptor, HsaRuntime, OwnedGpuAutonomousQueue,
    OwnedHsaExecutable, OwnedHsaPoolSlab,
};
use ferrite_hal::xdna2_vpe_fabric::{
    AmdgpuPrimeDevice, Xdna2Device, Xdna2Telemetry, find_render_node_by_pci_id,
};
use ferrite_kernels::GFX1201_BUNDLES;

use crate::engine::EngineError;
use crate::gpu_autonomous_aql::{
    AQL_MOE_MEGA_WORKER_KERNEL, AQL_MOE_ROUTER_MEGA_KERNEL, AqlMoeRouterAutoArgs,
};
use crate::hybrid_moe_zen5::{HYBRID_EXPERT_BYTES, HybridMailbox, Zen5HybridMoeServer};
use crate::rt_qsa_bvh8::{RtQsaBvh8Index, rt_qsa_bvh8_6d_enabled_from_env};
use crate::swmmac_24::{Swmmac24Mode, prune_and_pack_24_fp8, prune_and_pack_24_iu4};

/// Helper: allocate a setup/refresh `VramBuffer` while temporarily lifting
/// `rt.counters` freeze and restoring it immediately afterward.
pub(crate) fn alloc_vram_guarded(
    rt: &Arc<HipRuntime>,
    bytes: usize,
) -> Result<VramBuffer, EngineError> {
    let was_frozen = rt.counters.is_frozen();
    if was_frozen {
        rt.counters.unfreeze();
    }
    let res = VramBuffer::alloc(rt, bytes.max(64)).map_err(EngineError::Hal);
    if was_frozen {
        rt.counters.freeze();
    }
    res
}

/// Module #2: Device-resident RDNA 4 hardware BVH8 index for one QSA layer
/// (supports optional 6-D dual-orthogonal Tree B via `FERRITE_RT_QSA_BVH8_6D=1`).
pub struct RtQsaBvh8DeviceLayer {
    d_bvh: VramBuffer,
    d_l2p: VramBuffer,
    d_proj3: VramBuffer,
    d_bvh_b: Option<VramBuffer>,
    d_l2p_b: Option<VramBuffer>,
    d_proj3_b: Option<VramBuffer>,
    pub n_indexed_pages: u32,
    pub box_radius: f32,
    pub node_count: usize,
}

impl RtQsaBvh8DeviceLayer {
    /// Build host BVH8 index(es) (CPU-only, safe to parallelize across layers).
    pub fn build_host_indices(
        blk_k_bf16: &[u16],
        n_pages: usize,
        box_radius: f32,
        use_6d: bool,
    ) -> Result<(RtQsaBvh8Index, Option<RtQsaBvh8Index>), EngineError> {
        if n_pages == 0 || blk_k_bf16.len() < n_pages * 128 {
            return Err(EngineError::Backend(format!(
                "RtQsaBvh8DeviceLayer::build_host_indices invalid geometry n_pages={n_pages} len={}",
                blk_k_bf16.len()
            )));
        }
        // Fail closed against the kernel's `kRtQsaMaxPagesMask = 163840` bitmask:
        // more pages would silently truncate inside the device traversal.
        if n_pages > 163_840 {
            return Err(EngineError::Backend(format!(
                "RtQsaBvh8DeviceLayer::build_host_indices n_pages={n_pages} exceeds kernel page mask (163840)"
            )));
        }
        if !box_radius.is_finite() {
            return Err(EngineError::Backend(format!(
                "RtQsaBvh8DeviceLayer::build_host_indices box_radius={box_radius} is not finite"
            )));
        }
        let (proj3_a, proj3_b) = RtQsaBvh8Index::fit_proj6_from_bf16(blk_k_bf16, n_pages);
        let idx_a = RtQsaBvh8Index::build_from_bf16_keys(blk_k_bf16, n_pages, proj3_a, box_radius);
        let idx_b = if use_6d {
            Some(RtQsaBvh8Index::build_from_bf16_keys(blk_k_bf16, n_pages, proj3_b, box_radius))
        } else {
            None
        };
        Ok((idx_a, idx_b))
    }

    /// Upload pre-built host BVH8 index(es) to VRAM asynchronously (caller must
    /// call `stream.synchronize()` before dropping the host indices or launching).
    pub fn upload_prebuilt_async(
        rt: &Arc<HipRuntime>,
        stream: &HipStreamGuard,
        idx_a: &RtQsaBvh8Index,
        idx_b: Option<&RtQsaBvh8Index>,
        box_radius: f32,
    ) -> Result<Self, EngineError> {
        let d_bvh = alloc_vram_guarded(rt, idx_a.bvh_bytes())?;
        let d_l2p = alloc_vram_guarded(rt, idx_a.leaf_to_page.len() * 4)?;
        let d_proj3 = alloc_vram_guarded(rt, idx_a.proj3_f32.len() * 4)?;

        rt.memcpy_htod_async(d_bvh.ptr(), idx_a.nodes.as_ptr().cast(), idx_a.bvh_bytes(), stream.handle())
            .map_err(EngineError::Hal)?;
        rt.memcpy_htod_async(d_l2p.ptr(), idx_a.leaf_to_page.as_ptr().cast(), idx_a.leaf_to_page.len() * 4, stream.handle())
            .map_err(EngineError::Hal)?;
        rt.memcpy_htod_async(d_proj3.ptr(), idx_a.proj3_f32.as_ptr().cast(), idx_a.proj3_f32.len() * 4, stream.handle())
            .map_err(EngineError::Hal)?;

        let (d_bvh_b, d_l2p_b, d_proj3_b, extra_nodes) = if let Some(ib) = idx_b {
            let bb = alloc_vram_guarded(rt, ib.bvh_bytes())?;
            let lb = alloc_vram_guarded(rt, ib.leaf_to_page.len() * 4)?;
            let pb = alloc_vram_guarded(rt, ib.proj3_f32.len() * 4)?;
            rt.memcpy_htod_async(bb.ptr(), ib.nodes.as_ptr().cast(), ib.bvh_bytes(), stream.handle())
                .map_err(EngineError::Hal)?;
            rt.memcpy_htod_async(lb.ptr(), ib.leaf_to_page.as_ptr().cast(), ib.leaf_to_page.len() * 4, stream.handle())
                .map_err(EngineError::Hal)?;
            rt.memcpy_htod_async(pb.ptr(), ib.proj3_f32.as_ptr().cast(), ib.proj3_f32.len() * 4, stream.handle())
                .map_err(EngineError::Hal)?;
            (Some(bb), Some(lb), Some(pb), ib.nodes.len())
        } else {
            (None, None, None, 0)
        };

        Ok(Self {
            d_bvh,
            d_l2p,
            d_proj3,
            d_bvh_b,
            d_l2p_b,
            d_proj3_b,
            n_indexed_pages: idx_a.n_pages as u32,
            box_radius,
            node_count: idx_a.nodes.len() + extra_nodes,
        })
    }

    /// Fit 3-D (or 6-D dual-orthogonal) subspace, build 128-byte GFX12 BVH8 tree(s)
    /// from BF16 block keys, and upload planes to R9700 VRAM.
    pub fn build_and_upload(
        rt: &Arc<HipRuntime>,
        stream: &HipStreamGuard,
        blk_k_bf16: &[u16],
        n_pages: usize,
        box_radius: f32,
    ) -> Result<Self, EngineError> {
        let use_6d = rt_qsa_bvh8_6d_enabled_from_env();
        let (idx_a, idx_b) = Self::build_host_indices(blk_k_bf16, n_pages, box_radius, use_6d)?;
        let layer = Self::upload_prebuilt_async(rt, stream, &idx_a, idx_b.as_ref(), box_radius)?;
        stream.synchronize().map_err(EngineError::Hal)?;
        Ok(layer)
    }

    pub fn bvh_ptr(&self) -> u64 {
        self.d_bvh.ptr() as u64
    }

    pub fn l2p_ptr(&self) -> u64 {
        self.d_l2p.ptr() as u64
    }

    pub fn proj3_ptr(&self) -> u64 {
        self.d_proj3.ptr() as u64
    }

    pub fn bvh_b_ptr(&self) -> u64 {
        self.d_bvh_b.as_ref().map(|b| b.ptr() as u64).unwrap_or(0)
    }

    pub fn l2p_b_ptr(&self) -> u64 {
        self.d_l2p_b.as_ref().map(|b| b.ptr() as u64).unwrap_or(0)
    }

    pub fn proj3_b_ptr(&self) -> u64 {
        self.d_proj3_b.as_ref().map(|b| b.ptr() as u64).unwrap_or(0)
    }
}

/// Trunk projection target accelerated by Module #4A 2:4 Sparse SWMMAC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Swmmac24ProjKind {
    SsmInz,
    AttnQg,
}

/// Module #4A: Device-resident 2:4 structured-sparse SWMMAC weight bundle.
pub struct Swmmac24DeviceLayer {
    pub mode: Swmmac24Mode,
    pub n_dim: u32,
    pub k_dim: u32,
    d_w_comp: VramBuffer,
    d_w_idx: VramBuffer,
    d_w_scales: VramBuffer,
    pub total_vram_bytes: usize,
}

impl Swmmac24DeviceLayer {
    pub fn build_and_upload(
        rt: &Arc<HipRuntime>,
        stream: &HipStreamGuard,
        mode: Swmmac24Mode,
        weights_f32: &[f32],
        n_dim: usize,
        k_dim: usize,
    ) -> Result<Self, EngineError> {
        if !mode.is_enabled() {
            return Err(EngineError::Backend(
                "Swmmac24DeviceLayer requires Swmmac24Mode::Fp8 or Int4".into(),
            ));
        }
        if n_dim == 0 || !n_dim.is_multiple_of(16) || k_dim == 0 || !k_dim.is_multiple_of(128) {
            return Err(EngineError::Backend(format!(
                "Swmmac24DeviceLayer invalid shape ({n_dim}x{k_dim}): need n%16==0, k%128==0"
            )));
        }
        if weights_f32.len() != n_dim * k_dim {
            return Err(EngineError::Backend(format!(
                "Swmmac24DeviceLayer length {} != {}",
                weights_f32.len(),
                n_dim * k_dim
            )));
        }

        match mode {
            Swmmac24Mode::Fp8 => {
                let p = prune_and_pack_24_fp8(weights_f32, n_dim, k_dim);
                let d_w_comp = alloc_vram_guarded(rt, p.w_comp.len())?;
                let d_w_idx = alloc_vram_guarded(rt, p.w_idx.len() * 2)?;
                let d_w_scales = alloc_vram_guarded(rt, p.w_scales.len() * 4)?;
                rt.memcpy_htod_async(d_w_comp.ptr(), p.w_comp.as_ptr().cast(), p.w_comp.len(), stream.handle())
                    .map_err(EngineError::Hal)?;
                rt.memcpy_htod_async(d_w_idx.ptr(), p.w_idx.as_ptr().cast(), p.w_idx.len() * 2, stream.handle())
                    .map_err(EngineError::Hal)?;
                rt.memcpy_htod_async(d_w_scales.ptr(), p.w_scales.as_ptr().cast(), p.w_scales.len() * 4, stream.handle())
                    .map_err(EngineError::Hal)?;
                stream.synchronize().map_err(EngineError::Hal)?;
                Ok(Self {
                    mode,
                    n_dim: n_dim as u32,
                    k_dim: k_dim as u32,
                    d_w_comp,
                    d_w_idx,
                    d_w_scales,
                    total_vram_bytes: p.total_bytes(),
                })
            }
            Swmmac24Mode::Int4 => {
                let p = prune_and_pack_24_iu4(weights_f32, n_dim, k_dim);
                let d_w_comp = alloc_vram_guarded(rt, p.w_comp.len())?;
                let d_w_idx = alloc_vram_guarded(rt, p.w_idx.len() * 4)?;
                let d_w_scales = alloc_vram_guarded(rt, p.w_scales.len() * 4)?;
                rt.memcpy_htod_async(d_w_comp.ptr(), p.w_comp.as_ptr().cast(), p.w_comp.len(), stream.handle())
                    .map_err(EngineError::Hal)?;
                rt.memcpy_htod_async(d_w_idx.ptr(), p.w_idx.as_ptr().cast(), p.w_idx.len() * 4, stream.handle())
                    .map_err(EngineError::Hal)?;
                rt.memcpy_htod_async(d_w_scales.ptr(), p.w_scales.as_ptr().cast(), p.w_scales.len() * 4, stream.handle())
                    .map_err(EngineError::Hal)?;
                stream.synchronize().map_err(EngineError::Hal)?;
                Ok(Self {
                    mode,
                    n_dim: n_dim as u32,
                    k_dim: k_dim as u32,
                    d_w_comp,
                    d_w_idx,
                    d_w_scales,
                    total_vram_bytes: p.total_bytes(),
                })
            }
            Swmmac24Mode::Off => unreachable!(),
        }
    }

    pub fn w_comp_ptr(&self) -> u64 {
        self.d_w_comp.ptr() as u64
    }

    pub fn w_idx_ptr(&self) -> u64 {
        self.d_w_idx.ptr() as u64
    }

    pub fn w_scales_ptr(&self) -> u64 {
        self.d_w_scales.ptr() as u64
    }
}

/// Module #3: Live R9700 <-> Zen 5 coherent cold-MoE runtime.
/// Field declaration order guarantees `_server` joins all threads BEFORE
/// `mailbox_pin` and `_pool_bytes` are freed!
pub struct HybridMoeZen5DeviceState {
    _server: Zen5HybridMoeServer,
    mailbox_pin: PinnedHost,
    d_timed_out: VramBuffer,
    _pool_bytes: Vec<u8>,
    pub n_experts: usize,
    seq: AtomicU32,
    pub cold_route_expert: Option<u32>,
}

impl HybridMoeZen5DeviceState {
    pub fn start(
        rt: &Arc<HipRuntime>,
        pool_bytes: Vec<u8>,
        n_experts: usize,
    ) -> Result<Self, EngineError> {
        if n_experts == 0 || pool_bytes.len() < n_experts * HYBRID_EXPERT_BYTES {
            return Err(EngineError::Backend(format!(
                "HybridMoeZen5DeviceState invalid pool: {} B for {n_experts} experts (need {} B)",
                pool_bytes.len(),
                n_experts.saturating_mul(HYBRID_EXPERT_BYTES)
            )));
        }
        let mut mailbox_pin = PinnedHost::alloc_coherent(rt, std::mem::size_of::<HybridMailbox>())
            .map_err(EngineError::Hal)?;
        unsafe {
            std::ptr::write_bytes(
                mailbox_pin.as_mut_ptr(),
                0,
                std::mem::size_of::<HybridMailbox>(),
            );
        }
        let d_timed_out = alloc_vram_guarded(rt, 4)?;
        let pool_ptr = pool_bytes.as_ptr();
        let mb_ptr = mailbox_pin.as_mut_ptr().cast::<HybridMailbox>();
        let server = unsafe { Zen5HybridMoeServer::start(pool_ptr, n_experts, mb_ptr) };
        Ok(Self {
            _server: server,
            mailbox_pin,
            d_timed_out,
            _pool_bytes: pool_bytes,
            n_experts,
            seq: AtomicU32::new(0),
            cold_route_expert: None,
        })
    }

    pub fn mailbox_dev_ptr(&self) -> u64 {
        self.mailbox_pin.as_ptr() as u64
    }

    pub fn timed_out_dev_ptr(&self) -> u64 {
        self.d_timed_out.ptr() as u64
    }

    pub fn next_seq(&self) -> u32 {
        loop {
            let cur = self.seq.load(Ordering::Relaxed);
            let next = if cur == u32::MAX { 1 } else { cur + 1 };
            if self
                .seq
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }
}

/// Module #4B: Owned autonomous GPU hardware-doorbell HSA AQL MoE execution runtime.
/// Field drop order: queue -> slabs -> exe -> rt.
pub struct GpuAutonomousAqlDeviceState {
    queue: OwnedGpuAutonomousQueue,
    host_slab: OwnedHsaPoolSlab,
    gddr_slab: OwnedHsaPoolSlab,
    _exe: OwnedHsaExecutable,
    _rt: Arc<HsaRuntime>,
    k_worker: HsaKernelDescriptor,
    k_router_auto: HsaKernelDescriptor,
}

impl GpuAutonomousAqlDeviceState {
    pub const MAX_LAYERS: u32 = 40;
    pub const NUM_EXPERTS: u32 = 32;
    pub const OUT_WORDS: usize = (Self::MAX_LAYERS * Self::NUM_EXPERTS) as usize;

    pub fn init() -> Result<Self, EngineError> {
        let bundle = GFX1201_BUNDLES
            .iter()
            .find(|b| b.bundle_name == "ferrite_gpu_autonomous_aql")
            .ok_or_else(|| EngineError::Backend("ferrite_gpu_autonomous_aql bundle missing".into()))?;
        let hsaco_path = bundle
            .hsaco_path
            .ok_or_else(|| EngineError::Backend("FERRITE_GPU_AUTONOMOUS_AQL_HSACO not built".into()))?;
        let hsaco_raw = std::fs::read(hsaco_path)
            .map_err(|e| EngineError::Backend(format!("read {hsaco_path}: {e}")))?;
        let elf = extract_gfx1201_code_object(&hsaco_raw).map_err(EngineError::Hal)?;

        let rt = Arc::new(HsaRuntime::load().map_err(EngineError::Hal)?);
        rt.init().map_err(EngineError::Hal)?;
        let gpu = rt.select_gfx1201_agent().map_err(EngineError::Hal)?;
        let cpus = rt.cpu_agents().map_err(EngineError::Hal)?;
        let mut allow_agents = vec![gpu];
        allow_agents.extend_from_slice(&cpus);
        let faulted = Arc::new(AtomicBool::new(false));

        // ROCr invariant: load executable BEFORE creating queue.
        let exe = OwnedHsaExecutable::load(rt.clone(), gpu, elf, faulted.clone())
            .map_err(EngineError::Hal)?;
        let k_worker = exe
            .resolve_kernel(AQL_MOE_MEGA_WORKER_KERNEL)
            .map_err(EngineError::Hal)?;
        let k_router_auto = exe
            .resolve_kernel(AQL_MOE_ROUTER_MEGA_KERNEL)
            .map_err(EngineError::Hal)?;
        if k_worker.private_segment_size != 0 || k_router_auto.private_segment_size != 0 {
            return Err(EngineError::Backend(
                "non-zero private_segment_size in autonomous AQL kernels".into(),
            ));
        }

        let queue = OwnedGpuAutonomousQueue::new(rt.clone(), gpu, 4096, faulted.clone())
            .map_err(EngineError::Hal)?;

        let (host_pool, host_align) = rt.select_host_fine_pool().map_err(EngineError::Hal)?;
        let (gpu_pool, gpu_align) = rt.select_kernarg_pool(gpu).map_err(EngineError::Hal)?;
        let gddr_slab = OwnedHsaPoolSlab::allocate(rt.clone(), gpu_pool, gpu_align, 16_384, faulted.clone())
            .map_err(EngineError::Hal)?;
        rt.agents_allow_access(&allow_agents, gddr_slab.ptr())
            .map_err(EngineError::Hal)?;
        let host_slab = OwnedHsaPoolSlab::allocate(rt.clone(), host_pool, host_align, 131_072, faulted)
            .map_err(EngineError::Hal)?;
        rt.agents_allow_access(&allow_agents, host_slab.ptr())
            .map_err(EngineError::Hal)?;

        Ok(Self {
            queue,
            host_slab,
            gddr_slab,
            _exe: exe,
            _rt: rt,
            k_worker,
            k_router_auto,
        })
    }

    pub fn endpoints(&self) -> HsaGpuDoorbellEndpoints {
        self.queue.endpoints()
    }

    /// Execute an autonomous multi-layer GPU-enqueued MoE graph (up to `early_exit_layers`)
    /// with 1 CPU submission + 1 sync, returning the `[MAX_LAYERS * NUM_EXPERTS]` GDDR6 result words.
    pub fn execute_moe_pass(
        &mut self,
        seed: u64,
        early_exit_layers: u32,
    ) -> Result<Vec<u64>, EngineError> {
        let effective_layers = early_exit_layers.min(Self::MAX_LAYERS);
        let ep = self.queue.endpoints();
        let done_handle = self.queue.done_signal().handle;
        let gddr_out = self.gddr_slab.ptr().cast::<u64>();
        let hbase = self.host_slab.ptr().cast::<u8>();
        let seed_box = hbase.cast::<u64>();
        let rauto_ka_base = unsafe { hbase.add(4096) }; // 40 * 256 B
        let wka_base = unsafe { hbase.add(16_384) }; // 40 * 32 * 64 B = 81,920 B

        unsafe {
            std::ptr::write_bytes(gddr_out, 0, Self::OUT_WORDS);
            *seed_box = seed;
            for layer in 0..Self::MAX_LAYERS {
                let ka = rauto_ka_base
                    .add((layer as usize) * 256)
                    .cast::<AqlMoeRouterAutoArgs>();
                *ka = AqlMoeRouterAutoArgs {
                    ring_base_addr: ep.ring_base_addr,
                    ring_mask: ep.ring_mask,
                    _pad0: 0,
                    write_dispatch_id_ptr: ep.write_dispatch_id_ptr,
                    doorbell_mmio_ptr: ep.hardware_doorbell_ptr,
                    self_router_object: self.k_router_auto.kernel_object,
                    router_kernargs_base: rauto_ka_base as u64,
                    expert_kernel_object: self.k_worker.kernel_object,
                    expert_kernargs_base: wka_base as u64,
                    final_completion_signal: done_handle,
                    gddr_expert_out_ptr: gddr_out as u64,
                    initial_seed_ptr: seed_box as u64,
                    layer,
                    num_active_experts: Self::NUM_EXPERTS,
                    max_layers: Self::MAX_LAYERS,
                    early_exit_layers: effective_layers,
                };
            }
        }

        // Ring budget: seed packet + 1 self-chaining Mega-Expert packet/layer + 1 completion barrier
        // (33x fewer MEC packets and 0 inter-layer barrier drains!).
        let reserved_packets = if effective_layers == 0 {
            2u64
        } else {
            (effective_layers as u64) + 2
        };
        self.queue
            .submit_seed_and_wait_checked(
                32,
                32,
                self.k_router_auto.kernel_object,
                rauto_ka_base as u64,
                reserved_packets,
                5000,
            )
            .map_err(EngineError::Hal)?;

        let mut out = vec![0u64; Self::OUT_WORDS];
        unsafe {
            std::ptr::copy_nonoverlapping(gddr_out, out.as_mut_ptr(), Self::OUT_WORDS);
        }
        Ok(out)
    }
}

/// Module #5A: Live XDNA 2 Hippocampus NPU handle + zero-copy R9700 PRIME bridge.
pub struct Xdna2HippocampusDeviceState {
    pub dev: Xdna2Device,
    pub r9700_prime: Option<AmdgpuPrimeDevice>,
    pub telemetry: Xdna2Telemetry,
    pub verified_r9700_va: Option<u64>,
}

impl Xdna2HippocampusDeviceState {
    /// Open `/dev/accel/accel0`, query AIE2P telemetry, and verify a zero-copy
    /// 4 MiB `PRIME DMA-BUF` GPUVM bind on R9700 (`0x7551`) using RAII `OwnedDmabufFd`.
    pub fn open_and_verify() -> Result<Self, EngineError> {
        let dev = Xdna2Device::open_default().map_err(EngineError::Hal)?;
        let telemetry = dev.query_telemetry().map_err(EngineError::Hal)?;
        let r9700_prime = match find_render_node_by_pci_id("0x7551") {
            Some((path, _)) => Some(AmdgpuPrimeDevice::open(&path).map_err(EngineError::Hal)?),
            None => None,
        };
        let mut verified_r9700_va = None;
        if let Some(ref rdev) = r9700_prime {
            let bo = dev.alloc_shmem_bo(4 * 1024 * 1024).map_err(EngineError::Hal)?;
            let dmabuf = dev.export_prime_fd(bo.handle()).map_err(EngineError::Hal)?;
            let (_sz, va) = rdev
                .verify_zero_copy_prime_import(dmabuf.as_raw_fd())
                .map_err(EngineError::Hal)?;
            verified_r9700_va = Some(va);
        }
        Ok(Self {
            dev,
            r9700_prime,
            telemetry,
            verified_r9700_va,
        })
    }
}

#[allow(dead_code)]
fn _assert_send_sync_pointers(_: *mut c_void) {}
