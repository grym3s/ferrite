//! Discrete `gfx1201` (AMD Radeon AI PRO R9700, RDNA 4) Hardware Abstraction Layer.
//!
//! Incorporates every low-level safety invariant learned from `strix-engine`:
//! - Strict `gcnArchName == "gfx1201"` (PCI `0x7551`) selection; never hardcodes `hipSetDevice(0)`.
//! - Explicit discrete `VramArena` (`hipMalloc`) + small async H2D staging slot (no UMA spin-poll across OCuLink x4).
//! - Typed `KernelArgs` guaranteeing `kernelParams[i] = &arg` (`addr_of!`), never raw device pointers.
//! - `align_up(n, 16)` arena carver and `f32::from_bits(v as u32)` int-plane helpers.
//! - Fail-stop `mem::forget` teardown policy on failed `hipDeviceSynchronize`.
//! - Direct 64-byte HSA AQL kernel dispatch packet & tape replay structures.

pub mod aql;
pub mod aql_code;
pub mod arena;
pub mod hip_ffi;
pub mod hsa_aql;
pub mod kernel_args;
pub mod xdna2_vpe_fabric;

use serde::Serialize;
use thiserror::Error;

pub const GFX1201_PCI_ID: u32 = 0x7551;

#[derive(Debug, Error)]
pub enum HalError {
    #[error("failed to load runtime library {lib}: {msg}")]
    LibraryLoad { lib: &'static str, msg: String },
    #[error("no gfx1201 (RDNA 4) device visible; check ROCR_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES")]
    DeviceNotFound,
    #[error("HIP call {op} failed with code {code}")]
    Hip { op: &'static str, code: i32 },
    #[error("VRAM arena exhausted: requested {requested} B, remaining {remaining} B")]
    ArenaOom { requested: usize, remaining: usize },
    #[error("steady-state allocation forbidden after freeze ({kind})")]
    SteadyStateAlloc { kind: &'static str },
    #[error("invalid {op}: {msg}")]
    InvalidInput { op: &'static str, msg: String },
}

/// Silicon capability profile for AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Gfx1201Profile {
    pub gcn_arch: &'static str,
    pub pci_device_id: u32,
    pub wave_size: u32,
    pub cu_count: u32,
    pub wgp_count: u32,
    pub simd_count: u32,
    pub lds_bytes_per_cu: u32,
    pub mall_bytes: u64,
    pub vram_bytes: u64,
    pub peak_bandwidth_gbs: u32,
    pub wmma_fp8: bool,
    pub wmma_fp4: bool,
    pub wmma_int8: bool,
    pub wmma_bf16: bool,
    /// Discrete GDDR6 separated by OCuLink PCIe x4 (`3.6–7.2 GB/s`).
    pub unified_memory_zero_copy: bool,
}

pub const R9700_PROFILE: Gfx1201Profile = Gfx1201Profile {
    gcn_arch: "gfx1201",
    pci_device_id: GFX1201_PCI_ID,
    wave_size: 32,
    cu_count: 64,
    wgp_count: 32,
    simd_count: 128,
    lds_bytes_per_cu: 64 * 1024,
    mall_bytes: 64 * 1024 * 1024,
    vram_bytes: 32 * 1024 * 1024 * 1024,
    peak_bandwidth_gbs: 640,
    wmma_fp8: true,
    wmma_fp4: true,
    wmma_int8: true,
    wmma_bf16: true,
    unified_memory_zero_copy: false,
};

/// Returns `true` if `gcn_arch_name` (with optional `:sramecc-:xnack-` suffix) is `gfx1201`.
pub fn is_gfx1201_arch(gcn_arch_name: &str) -> bool {
    let base = gcn_arch_name.trim().split(':').next().unwrap_or("");
    base.eq_ignore_ascii_case("gfx1201")
}

/// Safe bit-cast for storing `u32`/`i32` values (token IDs, page table indices) inside `f32` planes.
/// Prevents the `val as f32` -> `0x3f800000` aperture-violation bug hit in Strix Engine.
#[inline]
pub const fn pack_i32_in_f32_lane(val: i32) -> f32 {
    f32::from_bits(val as u32)
}

#[inline]
pub const fn unpack_i32_from_f32_lane(lane: f32) -> i32 {
    lane.to_bits() as i32
}
