//! Dynamic `libhsa-runtime64` FFI, AQL ring writer, tape replay, and the
//! concrete VRAM arena for the discrete `gfx1201` HAL.
//!
//! Mirrors [`crate::hip_ffi`]'s loader pattern (never link-time): resolves the
//! HSA runtime entry points at run time, then adds the three Wave-2 Slice A
//! pieces the HIP layer cannot provide:
//! - [`AqlRingWriter`] — safe lock-free ring writer over a power-of-two
//!   `HsaKernelDispatchPacket` ring that enforces HSA's exact atomic publish
//!   order (packet body first, `Release` store of the `header|setup` word,
//!   then the doorbell),
//! - [`AqlTape::replay_into`] — zero-allocation replay of a recorded tape,
//! - [`VramArena`] — concrete `hipMalloc` arena over [`VramArenaPlanner`]
//!   with `slice_device_ptr` arithmetic and fail-stop teardown.
//!
//! The FFI signatures were verified against ROCm 10.1 `hsa.h`
//! (`/opt/rocm10/core-10.1/include/hsa/hsa.h`): `hsa_status_t` and the HSA
//! enums are C `int`-sized, `hsa_signal_value_t` is `int64_t`,
//! `hsa_queue_add_write_index_relaxed` returns the new write index, and
//! `hsa_signal_store_screlease` returns `void`.

use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use libloading::{Library, Symbol};

use crate::aql::{
    AqlTape, HsaKernelDispatchPacket, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_NONE,
    HSA_FENCE_SCOPE_SYSTEM, HSA_PACKET_HEADER_BARRIER, HSA_PACKET_TYPE_KERNEL_DISPATCH,
};
use crate::aql_code::{pack_kernargs, HsaKernelMeta};
use crate::arena::{align_up, VramArenaPlanner, VramSlice};
use crate::hip_ffi::{FailStop, HipRuntime, VramBuffer};
use crate::HalError;

/// `hsa_status_t::HSA_STATUS_SUCCESS`.
pub const HSA_STATUS_SUCCESS: u32 = 0;
/// `hsa_queue_type_t::HSA_QUEUE_TYPE_MULTI` (multi-producer queue, required
/// when both host and GPU CUs advance `write_dispatch_id` and ring doorbell).
pub const HSA_QUEUE_TYPE_MULTI: u32 = 0;
/// `hsa_queue_type_t::HSA_QUEUE_TYPE_SINGLE` (single-producer queue).
pub const HSA_QUEUE_TYPE_SINGLE: u32 = 1;
/// `hsa_agent_info_t::HSA_AGENT_INFO_NAME` (hsa.h: `char[64]`, NUL-terminated).
pub const HSA_AGENT_INFO_NAME: u32 = 0;
/// `hsa_agent_info_t::HSA_AGENT_INFO_DEVICE`.
pub const HSA_AGENT_INFO_DEVICE: u32 = 17;
/// `hsa_amd_agent_info_t::HSA_AMD_AGENT_INFO_HDP_FLUSH` (hsa_ext_amd.h).
pub const HSA_AMD_AGENT_INFO_HDP_FLUSH: u32 = 0xA00E;
/// `hsa_device_type_t::HSA_DEVICE_TYPE_CPU`.
pub const HSA_DEVICE_TYPE_CPU: u32 = 0;
/// `hsa_device_type_t::HSA_DEVICE_TYPE_GPU`.
pub const HSA_DEVICE_TYPE_GPU: u32 = 1;
/// `hsa_signal_condition_t::HSA_SIGNAL_CONDITION_NE`.
pub const HSA_SIGNAL_CONDITION_NE: u32 = 1;
/// `hsa_wait_state_t::HSA_WAIT_STATE_BLOCKED`.
pub const HSA_WAIT_STATE_BLOCKED: u32 = 0;
/// `hsa_profile_t::HSA_PROFILE_FULL` (hsa.h: BASE = 0, FULL = 1).
pub const HSA_PROFILE_FULL: u32 = 1;
/// `hsa_default_float_rounding_mode_t::HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT`.
pub const HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT: u32 = 0;
/// `hsa_symbol_kind_t::HSA_SYMBOL_KIND_KERNEL`.
pub const HSA_SYMBOL_KIND_KERNEL: u32 = 1;
/// `hsa_executable_symbol_info_t::HSA_EXECUTABLE_SYMBOL_INFO_TYPE`.
pub const HSA_EXECUTABLE_SYMBOL_INFO_TYPE: u32 = 0;
/// `..._INFO_KERNEL_KERNARG_SEGMENT_SIZE` (u32; multiple of 16).
pub const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE: u32 = 11;
/// `..._INFO_KERNEL_GROUP_SEGMENT_SIZE` (u32, per work-group).
pub const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE: u32 = 13;
/// `..._INFO_KERNEL_PRIVATE_SEGMENT_SIZE` (u32, per work-item).
pub const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE: u32 = 14;
/// `..._INFO_KERNEL_OBJECT` (u64 handle for the dispatch packet).
pub const HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT: u32 = 22;
/// `hsa_amd_segment_t::HSA_AMD_SEGMENT_GLOBAL`.
pub const HSA_AMD_SEGMENT_GLOBAL: u32 = 0;
/// `hsa_amd_memory_pool_global_flag_t::HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT`.
pub const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT: u32 = 1;
/// `..._GLOBAL_FLAG_FINE_GRAINED`.
pub const HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED: u32 = 2;
/// `hsa_amd_memory_pool_info_t::HSA_AMD_MEMORY_POOL_INFO_SEGMENT`.
pub const HSA_AMD_MEMORY_POOL_INFO_SEGMENT: u32 = 0;
/// `..._INFO_GLOBAL_FLAGS` (u32 bit-field).
pub const HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS: u32 = 1;
/// `..._INFO_RUNTIME_ALLOC_ALLOWED` (bool).
pub const HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED: u32 = 5;
/// `..._INFO_RUNTIME_ALLOC_ALIGNMENT` (size_t, power of two).
pub const HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALIGNMENT: u32 = 7;
/// `..._INFO_ACCESSIBLE_BY_ALL` (bool).
pub const HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL: u32 = 15;
/// `..._INFO_LOCATION` (`hsa_amd_memory_pool_location_t`).
pub const HSA_AMD_MEMORY_POOL_INFO_LOCATION: u32 = 17;
/// `hsa_amd_memory_pool_location_t::HSA_AMD_MEMORY_POOL_LOCATION_CPU`.
pub const HSA_AMD_MEMORY_POOL_LOCATION_CPU: u32 = 0;
/// `hsa_amd_memory_pool_location_t::HSA_AMD_MEMORY_POOL_LOCATION_GPU`.
pub const HSA_AMD_MEMORY_POOL_LOCATION_GPU: u32 = 1;

/// Candidate library names, tried in order by [`HsaRuntime::load`].
pub const LIBHSA_CANDIDATES: [&str; 3] = [
    "libhsa-runtime64.so.1",
    "/opt/rocm/lib/libhsa-runtime64.so.1",
    // Host fallback: this machine ships ROCm 10.1 under /opt/rocm10.
    "/opt/rocm10/core-10.1/lib/libhsa-runtime64.so.1",
];

/// Opaque `hsa_agent_t` handle (`struct hsa_agent_s { uint64_t handle; }`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaAgent {
    pub handle: u64,
}

/// Opaque `hsa_signal_t` handle (`struct hsa_signal_s { uint64_t handle; }`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaSignal {
    pub handle: u64,
}

/// Real `hsa_queue_t` (ROCm 10.1 `hsa.h`, `HSA_LARGE_MODEL` layout on
/// x86-64: no `reserved0` between `base_address` and `doorbell_signal`).
/// The runtime allocates the struct; this side reads `base_address`,
/// `doorbell_signal`, `size` and `id` through a `*mut HsaQueue`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HsaQueue {
    /// `hsa_queue_type32_t type`.
    pub type_: u32,
    /// `uint32_t features` (`hsa_queue_feature_t` bit-field).
    pub features: u32,
    /// `void* base_address` — start of the runtime-allocated AQL packet ring.
    pub base_address: *mut c_void,
    /// `hsa_signal_t doorbell_signal` — runtime-managed; the write index of
    /// the last packet written is stored here by the doorbell call.
    pub doorbell_signal: HsaSignal,
    /// `uint32_t size` — ring capacity in packets (power of two).
    pub size: u32,
    /// `uint32_t reserved1` — must be 0.
    pub reserved1: u32,
    /// `uint64_t id` — unique over the application lifetime.
    pub id: u64,
}

/// Compile-time pin of every `hsa_queue_t` field offset against ROCm 10.1
/// `hsa.h` (large model: `type` @0, `features` @4, `base_address` @8,
/// `doorbell_signal` @16, `size` @24, `reserved1` @28, `id` @32).
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<HsaQueue>() == 40);
    assert!(align_of::<HsaQueue>() == 8);
    assert!(offset_of!(HsaQueue, type_) == 0);
    assert!(offset_of!(HsaQueue, features) == 4);
    assert!(offset_of!(HsaQueue, base_address) == 8);
    assert!(offset_of!(HsaQueue, doorbell_signal) == 16);
    assert!(offset_of!(HsaQueue, size) == 24);
    assert!(offset_of!(HsaQueue, reserved1) == 28);
    assert!(offset_of!(HsaQueue, id) == 32);
    assert!(size_of::<HsaSignal>() == 8);
};

/// Prefix of ROCm 10.1 `amd_queue_v2_t` (`amd_hsa_queue.h`) up through
/// `write_dispatch_id` (offset `0x38` = 56 bytes).
#[repr(C, align(64))]
pub struct AmdQueueV2Prefix {
    pub hsa_queue: HsaQueue,
    pub caps: u32,
    pub reserved1: [u32; 3],
    pub write_dispatch_id: u64,
}

/// Prefix of ROCm 10.1 `amd_signal_t` (`amd_hsa_signal.h`) exposing the
/// hardware Command Processor doorbell MMIO pointer (offset `0x08` = 8 bytes).
#[repr(C, align(64))]
pub struct AmdSignalPrefix {
    pub kind: i64,
    pub hardware_doorbell_ptr: *mut u64,
}

/// GPU-side hardware doorbell endpoints for Module #4B CU self-enqueue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsaGpuDoorbellEndpoints {
    pub ring_base_addr: u64,
    pub ring_mask: u32,
    pub write_dispatch_id_ptr: u64,
    pub hardware_doorbell_ptr: u64,
    pub doorbell_kind: i64,
}

impl HsaGpuDoorbellEndpoints {
    /// Fail-closed validation required before allowing GPU CUs to write packets
    /// into the AQL ring and ring the Command Processor hardware doorbell.
    pub fn validate_for_gpu_self_enqueue(&self) -> Result<(), HalError> {
        if self.doorbell_kind != -1 {
            return Err(HalError::InvalidInput {
                op: "HsaGpuDoorbellEndpoints::validate_for_gpu_self_enqueue",
                msg: format!(
                    "expected AMD_SIGNAL_KIND_DOORBELL (-1), got {}",
                    self.doorbell_kind
                ),
            });
        }
        if self.ring_base_addr == 0
            || self.write_dispatch_id_ptr == 0
            || self.hardware_doorbell_ptr == 0
        {
            return Err(HalError::InvalidInput {
                op: "HsaGpuDoorbellEndpoints::validate_for_gpu_self_enqueue",
                msg: "null ring_base_addr, write_dispatch_id_ptr, or hardware_doorbell_ptr".into(),
            });
        }
        let ring_size = (self.ring_mask as u64).saturating_add(1);
        if self.ring_mask == 0 || !ring_size.is_power_of_two() {
            return Err(HalError::InvalidInput {
                op: "HsaGpuDoorbellEndpoints::validate_for_gpu_self_enqueue",
                msg: format!("ring_mask 0x{:x} does not encode a power-of-two ring >= 2", self.ring_mask),
            });
        }
        Ok(())
    }
}

const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(AmdQueueV2Prefix, write_dispatch_id) == 56);
    assert!(offset_of!(AmdSignalPrefix, kind) == 0);
    assert!(offset_of!(AmdSignalPrefix, hardware_doorbell_ptr) == 8);
};

/// Opaque `hsa_code_object_reader_t` handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaCodeObjectReader {
    pub handle: u64,
}

/// Opaque `hsa_executable_t` handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaExecutable {
    pub handle: u64,
}

/// Opaque `hsa_loaded_code_object_t` handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaLoadedCodeObject {
    pub handle: u64,
}

/// Opaque `hsa_executable_symbol_t` handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaExecutableSymbol {
    pub handle: u64,
}

/// Opaque `hsa_amd_memory_pool_t` handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaMemoryPool {
    pub handle: u64,
}

/// ROCr `hsa_amd_hdp_flush_t` (`HSA_AMD_AGENT_INFO_HDP_FLUSH = 0xA00E`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HsaAmdHdpFlush {
    pub hdp_mem_flush_cntl: *mut u32,
    pub hdp_reg_flush_cntl: *mut u32,
}

impl Default for HsaAmdHdpFlush {
    fn default() -> Self {
        Self {
            hdp_mem_flush_cntl: std::ptr::null_mut(),
            hdp_reg_flush_cntl: std::ptr::null_mut(),
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<HsaAmdHdpFlush>() == 16);
};

// ---------------------------------------------------------------------------
// Raw function pointer types (verified against ROCm 10.1 hsa.h).
// ---------------------------------------------------------------------------

type FnHsaInit = unsafe extern "C" fn() -> u32;
type FnHsaShutDown = unsafe extern "C" fn() -> u32;
type FnAgentGetInfo = unsafe extern "C" fn(HsaAgent, u32, *mut c_void) -> u32;
type FnIterateAgents = unsafe extern "C" fn(
    unsafe extern "C" fn(HsaAgent, *mut c_void) -> u32,
    *mut c_void,
) -> u32;
type FnQueueCreate = unsafe extern "C" fn(
    HsaAgent,
    u32,
    u32,
    Option<unsafe extern "C" fn(u32, *mut HsaQueue, *mut c_void)>,
    *mut c_void,
    u32,
    u32,
    *mut *mut HsaQueue,
) -> u32;
type FnQueueDestroy = unsafe extern "C" fn(*mut HsaQueue) -> u32;
/// `hsa.h` documents "@return Previous value of the write index" for the
/// `scacq_screl` family (the `relaxed` alias `@copydoc`s it). Callers must
/// not assume either direction — [`HsaQueueHandle::base_write_index`] loads
/// the index explicitly instead.
type FnQueueAddWriteIndexRelaxed = unsafe extern "C" fn(*const HsaQueue, u64) -> u64;
type FnQueueStoreWriteIndexScrelease = unsafe extern "C" fn(*const HsaQueue, u64);
type FnQueueLoadReadIndexScacquire = unsafe extern "C" fn(*const HsaQueue) -> u64;
type FnQueueLoadWriteIndexRelaxed = unsafe extern "C" fn(*const HsaQueue) -> u64;
type FnSignalCreate = unsafe extern "C" fn(i64, u32, *const HsaAgent, *mut HsaSignal) -> u32;
type FnSignalDestroy = unsafe extern "C" fn(HsaSignal) -> u32;
type FnSignalStoreRelaxed = unsafe extern "C" fn(HsaSignal, i64);
/// `hsa_signal_store_screlease` returns `void` (verified in hsa.h:1497).
type FnSignalStoreScrelease = unsafe extern "C" fn(HsaSignal, i64);
type FnSignalWaitScacquire = unsafe extern "C" fn(HsaSignal, u32, i64, u64, u32) -> i64;
// -- Wave 14 Slice A: code object, executable, symbol and AMD pool FFI ----
type FnCodeObjectReaderCreateFromMemory =
    unsafe extern "C" fn(*const c_void, usize, *mut HsaCodeObjectReader) -> u32;
type FnCodeObjectReaderDestroy = unsafe extern "C" fn(HsaCodeObjectReader) -> u32;
type FnExecutableCreateAlt =
    unsafe extern "C" fn(u32, u32, *const c_char, *mut HsaExecutable) -> u32;
type FnExecutableLoadAgentCodeObject = unsafe extern "C" fn(
    HsaExecutable,
    HsaAgent,
    HsaCodeObjectReader,
    *const c_char,
    *mut HsaLoadedCodeObject,
) -> u32;
type FnExecutableFreeze = unsafe extern "C" fn(HsaExecutable, *const c_char) -> u32;
type FnExecutableDestroy = unsafe extern "C" fn(HsaExecutable) -> u32;
type FnExecutableGetSymbolByName =
    unsafe extern "C" fn(HsaExecutable, *const c_char, *const HsaAgent, *mut HsaExecutableSymbol) -> u32;
type FnExecutableSymbolGetInfo = unsafe extern "C" fn(HsaExecutableSymbol, u32, *mut c_void) -> u32;
type FnAmdAgentIterateMemoryPools = unsafe extern "C" fn(
    HsaAgent,
    unsafe extern "C" fn(HsaMemoryPool, *mut c_void) -> u32,
    *mut c_void,
) -> u32;
type FnAmdMemoryPoolGetInfo = unsafe extern "C" fn(HsaMemoryPool, u32, *mut c_void) -> u32;
type FnAmdMemoryPoolAllocate = unsafe extern "C" fn(HsaMemoryPool, usize, u32, *mut *mut c_void) -> u32;
type FnAmdMemoryPoolFree = unsafe extern "C" fn(*mut c_void) -> u32;
/// `flags` is reserved and must be NULL (hsa_ext_amd.h:2704).
type FnAmdAgentsAllowAccess =
    unsafe extern "C" fn(u32, *const HsaAgent, *const u32, *const c_void) -> u32;

/// Resolve one symbol; errors name the missing entry point.
fn resolve<T>(lib: &Library, name: &'static str) -> Result<T, String>
where
    T: Copy,
{
    let sym: Symbol<T> = unsafe { lib.get::<T>(name.as_bytes()) }.map_err(|e| e.to_string())?;
    Ok(*sym)
}

/// Loaded HSA runtime plus every resolved entry point. Clone cheaply via `Arc`.
pub struct HsaRuntime {
    library: Library,
    lib_name: &'static str,
    f_hsa_init: FnHsaInit,
    f_hsa_shut_down: FnHsaShutDown,
    f_agent_get_info: FnAgentGetInfo,
    f_iterate_agents: FnIterateAgents,
    f_queue_create: FnQueueCreate,
    f_queue_destroy: FnQueueDestroy,
    f_queue_add_write_index_relaxed: FnQueueAddWriteIndexRelaxed,
    f_queue_store_write_index_screlease: Option<FnQueueStoreWriteIndexScrelease>,
    f_queue_load_read_index_scacquire: FnQueueLoadReadIndexScacquire,
    f_queue_load_write_index_relaxed: FnQueueLoadWriteIndexRelaxed,
    f_signal_create: FnSignalCreate,
    f_signal_destroy: FnSignalDestroy,
    f_signal_store_relaxed: Option<FnSignalStoreRelaxed>,
    f_signal_store_screlease: FnSignalStoreScrelease,
    f_signal_wait_scacquire: FnSignalWaitScacquire,
    f_code_object_reader_create_from_memory: FnCodeObjectReaderCreateFromMemory,
    f_code_object_reader_destroy: FnCodeObjectReaderDestroy,
    f_executable_create_alt: FnExecutableCreateAlt,
    f_executable_load_agent_code_object: FnExecutableLoadAgentCodeObject,
    f_executable_freeze: FnExecutableFreeze,
    f_executable_destroy: FnExecutableDestroy,
    f_executable_get_symbol_by_name: FnExecutableGetSymbolByName,
    f_executable_symbol_get_info: FnExecutableSymbolGetInfo,
    f_amd_agent_iterate_memory_pools: FnAmdAgentIterateMemoryPools,
    f_amd_memory_pool_get_info: FnAmdMemoryPoolGetInfo,
    f_amd_memory_pool_allocate: FnAmdMemoryPoolAllocate,
    f_amd_memory_pool_free: FnAmdMemoryPoolFree,
    f_amd_agents_allow_access: FnAmdAgentsAllowAccess,
}

/// ROCr queue error callback: prints the HSA status to stderr. Observed
/// 2026-12-15 on gfx1201: a `hsa_queue_create` with a NULL callback lets the
/// queue worker stall after the first dispatch (later doorbells never
/// consume); a registered callback keeps the worker alive across batches.
unsafe extern "C" fn queue_error_cb(status: u32, _queue: *mut HsaQueue, _data: *mut c_void) {
    eprintln!("  [ferrite-hal queue error status={status}]");
}

impl HsaRuntime {
    /// Load with the default candidate list (see [`LIBHSA_CANDIDATES`]).
    pub fn load() -> Result<Self, HalError> {
        Self::load_from(&LIBHSA_CANDIDATES)
    }

    /// Try each candidate in order; the first that opens AND resolves every
    /// symbol wins. Returns [`HalError::LibraryLoad`] listing every failure.
    pub fn load_from(candidates: &[&'static str]) -> Result<Self, HalError> {
        let first = candidates.first().copied().unwrap_or("libhsa-runtime64.so.1");
        let mut errors: Vec<String> = Vec::new();
        for cand in candidates {
            match unsafe { Library::new(cand) } {
                Ok(library) => match Self::from_library(library, cand) {
                    Ok(rt) => return Ok(rt),
                    Err(e) => errors.push(format!("{cand}: {e}")),
                },
                Err(e) => errors.push(format!("{cand}: {e}")),
            }
        }
        Err(HalError::LibraryLoad {
            lib: first,
            msg: errors.join("; "),
        })
    }

    fn from_library(library: Library, name: &'static str) -> Result<Self, String> {
        macro_rules! s {
            ($t:ty, $n:literal) => {
                resolve::<$t>(&library, $n).map_err(|e| format!("{}: {e}", $n))?
            };
        }
        // Resolve every symbol BEFORE moving `library` into the struct.
        let f_hsa_init = s!(FnHsaInit, "hsa_init");
        let f_hsa_shut_down = s!(FnHsaShutDown, "hsa_shut_down");
        let f_agent_get_info = s!(FnAgentGetInfo, "hsa_agent_get_info");
        let f_iterate_agents = s!(FnIterateAgents, "hsa_iterate_agents");
        let f_queue_create = s!(FnQueueCreate, "hsa_queue_create");
        let f_queue_destroy = s!(FnQueueDestroy, "hsa_queue_destroy");
        let f_queue_add_write_index_relaxed =
            s!(FnQueueAddWriteIndexRelaxed, "hsa_queue_add_write_index_relaxed");
        let f_queue_store_write_index_screlease = resolve::<FnQueueStoreWriteIndexScrelease>(
            &library,
            "hsa_queue_store_write_index_screlease",
        )
        .ok();
        let f_queue_load_read_index_scacquire =
            s!(FnQueueLoadReadIndexScacquire, "hsa_queue_load_read_index_scacquire");
        let f_queue_load_write_index_relaxed =
            s!(FnQueueLoadWriteIndexRelaxed, "hsa_queue_load_write_index_relaxed");
        let f_signal_create = s!(FnSignalCreate, "hsa_signal_create");
        let f_signal_destroy = s!(FnSignalDestroy, "hsa_signal_destroy");
        let f_signal_store_relaxed =
            resolve::<FnSignalStoreRelaxed>(&library, "hsa_signal_store_relaxed").ok();
        let f_signal_store_screlease = s!(FnSignalStoreScrelease, "hsa_signal_store_screlease");
        let f_signal_wait_scacquire = s!(FnSignalWaitScacquire, "hsa_signal_wait_scacquire");
        let f_code_object_reader_create_from_memory =
            s!(FnCodeObjectReaderCreateFromMemory, "hsa_code_object_reader_create_from_memory");
        let f_code_object_reader_destroy =
            s!(FnCodeObjectReaderDestroy, "hsa_code_object_reader_destroy");
        let f_executable_create_alt = s!(FnExecutableCreateAlt, "hsa_executable_create_alt");
        let f_executable_load_agent_code_object =
            s!(FnExecutableLoadAgentCodeObject, "hsa_executable_load_agent_code_object");
        let f_executable_freeze = s!(FnExecutableFreeze, "hsa_executable_freeze");
        let f_executable_destroy = s!(FnExecutableDestroy, "hsa_executable_destroy");
        let f_executable_get_symbol_by_name =
            s!(FnExecutableGetSymbolByName, "hsa_executable_get_symbol_by_name");
        let f_executable_symbol_get_info =
            s!(FnExecutableSymbolGetInfo, "hsa_executable_symbol_get_info");
        let f_amd_agent_iterate_memory_pools =
            s!(FnAmdAgentIterateMemoryPools, "hsa_amd_agent_iterate_memory_pools");
        let f_amd_memory_pool_get_info =
            s!(FnAmdMemoryPoolGetInfo, "hsa_amd_memory_pool_get_info");
        let f_amd_memory_pool_allocate =
            s!(FnAmdMemoryPoolAllocate, "hsa_amd_memory_pool_allocate");
        let f_amd_memory_pool_free = s!(FnAmdMemoryPoolFree, "hsa_amd_memory_pool_free");
        let f_amd_agents_allow_access =
            s!(FnAmdAgentsAllowAccess, "hsa_amd_agents_allow_access");
        Ok(Self {
            library,
            lib_name: name,
            f_hsa_init,
            f_hsa_shut_down,
            f_agent_get_info,
            f_iterate_agents,
            f_queue_create,
            f_queue_destroy,
            f_queue_add_write_index_relaxed,
            f_queue_store_write_index_screlease,
            f_queue_load_read_index_scacquire,
            f_queue_load_write_index_relaxed,
            f_signal_create,
            f_signal_destroy,
            f_signal_store_relaxed,
            f_signal_store_screlease,
            f_signal_wait_scacquire,
            f_code_object_reader_create_from_memory,
            f_code_object_reader_destroy,
            f_executable_create_alt,
            f_executable_load_agent_code_object,
            f_executable_freeze,
            f_executable_destroy,
            f_executable_get_symbol_by_name,
            f_executable_symbol_get_info,
            f_amd_agent_iterate_memory_pools,
            f_amd_memory_pool_get_info,
            f_amd_memory_pool_allocate,
            f_amd_memory_pool_free,
            f_amd_agents_allow_access,
        })
    }

    /// Name of the candidate that actually loaded (evidence for logs/tests).
    pub fn lib_name(&self) -> &'static str {
        self.lib_name
    }

    /// The underlying `libloading` handle (tests read fake state through it).
    pub fn library(&self) -> &Library {
        &self.library
    }

    fn hsa(&self, op: &'static str, code: u32) -> Result<u32, HalError> {
        if code == HSA_STATUS_SUCCESS {
            Ok(code)
        } else {
            Err(HalError::Hip {
                op,
                code: code as i32,
            })
        }
    }

    /// `hsa_init`.
    pub fn init(&self) -> Result<(), HalError> {
        let code = unsafe { (self.f_hsa_init)() };
        self.hsa("hsa_init", code).map(|_| ())
    }

    /// `hsa_signal_wait_scacquire(signal, NE, value, timeout_hint, BLOCKED)`
    /// on a raw handle; returns the observed value (ROCr 10.1 stores -1 on
    /// packet completion).
    pub fn signal_wait_ne(&self, signal: HsaSignal, value: i64, timeout_ns: u64) -> i64 {
        unsafe {
            (self.f_signal_wait_scacquire)(
                signal,
                HSA_SIGNAL_CONDITION_NE,
                value,
                timeout_ns,
                HSA_WAIT_STATE_BLOCKED,
            )
        }
    }

    /// `hsa_shut_down`.
    pub fn shut_down(&self) -> Result<(), HalError> {
        let code = unsafe { (self.f_hsa_shut_down)() };
        self.hsa("hsa_shut_down", code).map(|_| ())
    }

    /// `hsa_agent_get_info(HSA_AGENT_INFO_DEVICE)`: `true` for GPU agents.
    pub fn agent_is_gpu(&self, agent: HsaAgent) -> Result<bool, HalError> {
        let mut dev: u32 = 0;
        let code = unsafe {
            (self.f_agent_get_info)(
                agent,
                HSA_AGENT_INFO_DEVICE,
                std::ptr::addr_of_mut!(dev).cast::<c_void>(),
            )
        };
        self.hsa("hsa_agent_get_info", code)?;
        Ok(dev == HSA_DEVICE_TYPE_GPU)
    }

    /// Enumerate every agent; returns the handles of GPU agents only.
    pub fn gpu_agents(&self) -> Result<Vec<HsaAgent>, HalError> {
        let mut gpus = Vec::new();
        for agent in self.all_agents()? {
            if self.agent_is_gpu(agent)? {
                gpus.push(agent);
            }
        }
        Ok(gpus)
    }

    /// Enumerate every agent; returns the handles of CPU agents only.
    pub fn cpu_agents(&self) -> Result<Vec<HsaAgent>, HalError> {
        let mut cpus = Vec::new();
        for agent in self.all_agents()? {
            let mut dev: u32 = u32::MAX;
            let code = unsafe {
                (self.f_agent_get_info)(
                    agent,
                    HSA_AGENT_INFO_DEVICE,
                    std::ptr::addr_of_mut!(dev).cast::<c_void>(),
                )
            };
            self.hsa("hsa_agent_get_info", code)?;
            if dev == HSA_DEVICE_TYPE_CPU {
                cpus.push(agent);
            }
        }
        Ok(cpus)
    }

    /// `hsa_agent_get_info(HSA_AMD_AGENT_INFO_HDP_FLUSH)`: returns the card's
    /// `HDP_MEM_FLUSH_CNTL` register pointer for flushing BAR writes to VRAM.
    pub fn agent_hdp_flush(&self, agent: HsaAgent) -> Result<*mut u32, HalError> {
        let mut hdp = HsaAmdHdpFlush::default();
        let code = unsafe {
            (self.f_agent_get_info)(
                agent,
                HSA_AMD_AGENT_INFO_HDP_FLUSH,
                std::ptr::addr_of_mut!(hdp).cast::<c_void>(),
            )
        };
        self.hsa("hsa_agent_get_info", code)?;
        Ok(hdp.hdp_mem_flush_cntl)
    }

    /// Enumerate every agent handle (`hsa_iterate_agents`, CPU included).
    pub fn all_agents(&self) -> Result<Vec<HsaAgent>, HalError> {
        struct Ctx {
            agents: Vec<HsaAgent>,
        }
        unsafe extern "C" fn collect(agent: HsaAgent, data: *mut c_void) -> u32 {
            let ctx = unsafe { &mut *(data.cast::<Ctx>()) };
            ctx.agents.push(agent);
            HSA_STATUS_SUCCESS
        }
        let mut ctx = Ctx { agents: Vec::new() };
        let code = unsafe {
            (self.f_iterate_agents)(collect, std::ptr::addr_of_mut!(ctx).cast::<c_void>())
        };
        self.hsa("hsa_iterate_agents", code)?;
        Ok(ctx.agents)
    }

    /// `hsa_agent_get_info(HSA_AGENT_INFO_NAME)`: the NUL-terminated
    /// `char[64]` agent name (e.g. `"gfx1201"` on the R9700 GPU agent).
    pub fn agent_name(&self, agent: HsaAgent) -> Result<String, HalError> {
        let mut buf = [0u8; 64];
        let code = unsafe {
            (self.f_agent_get_info)(
                agent,
                HSA_AGENT_INFO_NAME,
                std::ptr::addr_of_mut!(buf).cast::<c_void>(),
            )
        };
        self.hsa("hsa_agent_get_info", code)?;
        let end = buf.iter().position(|b| *b == 0).unwrap_or(64);
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    /// Fail-closed selection of the exact GPU agent whose `HSA_AGENT_INFO_NAME`
    /// starts with `"gfx1201"`. The host has two GPU agents (iGPU `gfx1151`
    /// + R9700 `gfx1201`), so never hardcode an index.
    pub fn select_gfx1201_agent(&self) -> Result<HsaAgent, HalError> {
        let mut found: Option<HsaAgent> = None;
        for agent in self.all_agents()? {
            if !self.agent_is_gpu(agent)? {
                continue;
            }
            if self.agent_name(agent)?.starts_with("gfx1201") {
                if found.is_some() {
                    return Err(HalError::DeviceNotFound);
                }
                found = Some(agent);
            }
        }
        found.ok_or(HalError::DeviceNotFound)
    }

    /// Pick the best kernarg memory pool of `agent`: global segment,
    /// runtime-alloc allowed, `RUNTIME_ALLOC_ALIGNMENT` known. Preference
    /// score: `KERNARG_INIT` flag (2) + `FINE_GRAINED` flag (1). ROCm 10.1
    /// marks the R9700 VRAM pool `COARSE_GRAINED` only (observed
    /// 2026-12-15: flags=4, allowed=1, align=4096), so the KERNARG_INIT
    /// bit is a preference, never a hard requirement — ROCr itself serves
    /// kernargs from the agent's global pool. Returns the pool plus its
    /// allocation alignment.
    pub fn select_kernarg_pool(&self, agent: HsaAgent) -> Result<(HsaMemoryPool, usize), HalError> {
        struct Ctx {
            rt: *const HsaRuntime,
            best: Option<(HsaMemoryPool, usize, u32)>, // (pool, align, score)
        }
        unsafe extern "C" fn visit(pool: HsaMemoryPool, data: *mut c_void) -> u32 {
            let ctx = unsafe { &mut *(data.cast::<Ctx>()) };
            let rt = unsafe { &*ctx.rt };
            let mut segment: u32 = u32::MAX;
            let mut flags: u32 = 0;
            let mut allowed: u8 = 0;
            let mut align: usize = 0;
            if rt.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &mut segment).is_err() {
                return HSA_STATUS_SUCCESS;
            }
            if segment != HSA_AMD_SEGMENT_GLOBAL {
                return HSA_STATUS_SUCCESS;
            }
            if rt.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &mut flags).is_err() {
                return HSA_STATUS_SUCCESS;
            }
            if rt
                .pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &mut allowed)
                .is_err()
                || allowed == 0
            {
                return HSA_STATUS_SUCCESS;
            }
            if rt
                .pool_get_info(
                    pool,
                    HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALIGNMENT,
                    &mut align,
                )
                .is_err()
                || align == 0
            {
                return HSA_STATUS_SUCCESS;
            }
            let score = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT != 0) as u32 * 2
                + (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED != 0) as u32;
            let better = match ctx.best {
                None => true,
                Some((_, _, prev)) => score > prev,
            };
            if better {
                ctx.best = Some((pool, align, score));
            }
            HSA_STATUS_SUCCESS
        }
        let mut ctx = Ctx { rt: self, best: None };
        let code = unsafe {
            (self.f_amd_agent_iterate_memory_pools)(
                agent,
                visit,
                std::ptr::addr_of_mut!(ctx).cast::<c_void>(),
            )
        };
        self.hsa("hsa_amd_agent_iterate_memory_pools", code)?;
        ctx.best
            .map(|(pool, align, _)| (pool, align))
            .ok_or(HalError::DeviceNotFound)
    }

    /// Pick a host-resident fine-grained global memory pool (for pinned/host-side
    /// kernargs when a GPU lacks Large BAR). Iterates [`cpu_agents`](Self::cpu_agents)
    /// and selects a `GLOBAL` + `FINE_GRAINED` + `RUNTIME_ALLOC_ALLOWED` pool.
    pub fn select_host_fine_pool(&self) -> Result<(HsaMemoryPool, usize), HalError> {
        struct Ctx {
            rt: *const HsaRuntime,
            best: Option<(HsaMemoryPool, usize, u32)>,
        }
        unsafe extern "C" fn visit(pool: HsaMemoryPool, data: *mut c_void) -> u32 {
            let ctx = unsafe { &mut *(data.cast::<Ctx>()) };
            let rt = unsafe { &*ctx.rt };
            let mut segment: u32 = u32::MAX;
            let mut flags: u32 = 0;
            let mut allowed: u8 = 0;
            let mut align: usize = 0;
            if rt.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &mut segment).is_err()
                || segment != HSA_AMD_SEGMENT_GLOBAL
            {
                return HSA_STATUS_SUCCESS;
            }
            if rt.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &mut flags).is_err()
                || (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) == 0
            {
                return HSA_STATUS_SUCCESS;
            }
            if rt
                .pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &mut allowed)
                .is_err()
                || allowed == 0
            {
                return HSA_STATUS_SUCCESS;
            }
            if rt
                .pool_get_info(
                    pool,
                    HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALIGNMENT,
                    &mut align,
                )
                .is_err()
                || align == 0
            {
                return HSA_STATUS_SUCCESS;
            }
            let mut loc: u32 = HSA_AMD_MEMORY_POOL_LOCATION_CPU;
            if rt
                .pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_LOCATION, &mut loc)
                .is_ok()
                && loc != HSA_AMD_MEMORY_POOL_LOCATION_CPU
            {
                return HSA_STATUS_SUCCESS;
            }
            let mut accessible: u8 = 0;
            let _ = rt.pool_get_info(
                pool,
                HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL,
                &mut accessible,
            );
            let score = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT != 0) as u32 * 2
                + (accessible != 0) as u32;
            let better = match ctx.best {
                None => true,
                Some((_, _, prev)) => score > prev,
            };
            if better {
                ctx.best = Some((pool, align, score));
            }
            HSA_STATUS_SUCCESS
        }
        let mut ctx = Ctx { rt: self, best: None };
        for cpu in self.cpu_agents()? {
            let code = unsafe {
                (self.f_amd_agent_iterate_memory_pools)(
                    cpu,
                    visit,
                    std::ptr::addr_of_mut!(ctx).cast::<c_void>(),
                )
            };
            self.hsa("hsa_amd_agent_iterate_memory_pools", code)?;
        }
        ctx.best
            .map(|(pool, align, _)| (pool, align))
            .ok_or(HalError::DeviceNotFound)
    }

    /// `hsa_queue_store_write_index_screlease(queue, value)`.
    pub fn queue_store_write_index_screlease(
        &self,
        queue: *const HsaQueue,
        value: u64,
    ) -> Result<(), HalError> {
        let f = self.f_queue_store_write_index_screlease.ok_or_else(|| {
            HalError::LibraryLoad {
                lib: self.lib_name,
                msg: "missing symbol hsa_queue_store_write_index_screlease".to_owned(),
            }
        })?;
        unsafe { f(queue, value) };
        Ok(())
    }

    /// `hsa_signal_store_relaxed(signal, value)` (falls back to `screlease` if absent).
    pub fn signal_store_relaxed(&self, signal: HsaSignal, value: i64) {
        if let Some(f) = self.f_signal_store_relaxed {
            unsafe { f(signal, value) };
        } else {
            unsafe { (self.f_signal_store_screlease)(signal, value) };
        }
    }

    /// Raw `hsa_amd_memory_pool_get_info` into a typed out-param.
    fn pool_get_info<T>(&self, pool: HsaMemoryPool, attr: u32, out: &mut T) -> Result<(), HalError> {
        let code = unsafe {
            (self.f_amd_memory_pool_get_info)(
                pool,
                attr,
                std::ptr::addr_of_mut!(*out).cast::<c_void>(),
            )
        };
        self.hsa("hsa_amd_memory_pool_get_info", code).map(|_| ())
    }

    /// Raw `hsa_executable_symbol_get_info` into a typed out-param.
    fn symbol_get_info<T>(
        &self,
        symbol: HsaExecutableSymbol,
        attr: u32,
        out: &mut T,
    ) -> Result<(), HalError> {
        let code = unsafe {
            (self.f_executable_symbol_get_info)(
                symbol,
                attr,
                std::ptr::addr_of_mut!(*out).cast::<c_void>(),
            )
        };
        self.hsa("hsa_executable_symbol_get_info", code).map(|_| ())
    }

    /// `hsa_amd_memory_pool_allocate(size, flags = 0)` from `pool`.
    pub fn pool_allocate(&self, pool: HsaMemoryPool, size: usize) -> Result<*mut c_void, HalError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code =
            unsafe { (self.f_amd_memory_pool_allocate)(pool, size, 0, &mut ptr) };
        self.hsa("hsa_amd_memory_pool_allocate", code)?;
        Ok(ptr)
    }

    /// `hsa_amd_memory_pool_free`.
    pub fn pool_free(&self, ptr: *mut c_void) -> Result<(), HalError> {
        let code = unsafe { (self.f_amd_memory_pool_free)(ptr) };
        self.hsa("hsa_amd_memory_pool_free", code).map(|_| ())
    }

    /// `hsa_amd_agents_allow_access(num, agents, flags = NULL, ptr)`.
    pub fn agents_allow_access(
        &self,
        agents: &[HsaAgent],
        ptr: *const c_void,
    ) -> Result<(), HalError> {
        let code = unsafe {
            (self.f_amd_agents_allow_access)(
                agents.len() as u32,
                agents.as_ptr(),
                std::ptr::null(),
                ptr,
            )
        };
        self.hsa("hsa_amd_agents_allow_access", code).map(|_| ())
    }

    /// `hsa_amd_memory_pool_get_info(ACCESSIBLE_BY_ALL)` as `bool`.
    pub fn pool_accessible_by_all(&self, pool: HsaMemoryPool) -> Result<bool, HalError> {
        let mut val: u8 = 0;
        self.pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &mut val)?;
        Ok(val != 0)
    }

    /// `hsa_queue_create` a single-producer queue of `size` packets. The
    /// queue error callback is always registered (see [`queue_error_cb`]).
    pub fn queue_create(&self, agent: HsaAgent, size: u32) -> Result<HsaQueueHandle<'_>, HalError> {
        self.queue_create_typed(agent, size, HSA_QUEUE_TYPE_SINGLE)
    }

    /// `hsa_queue_create` a multi-producer queue (`HSA_QUEUE_TYPE_MULTI`) for
    /// Module #4B autonomous GPU hardware-doorbell self-enqueue.
    pub fn queue_create_multi(
        &self,
        agent: HsaAgent,
        size: u32,
    ) -> Result<HsaQueueHandle<'_>, HalError> {
        self.queue_create_typed(agent, size, HSA_QUEUE_TYPE_MULTI)
    }

    fn queue_create_typed(
        &self,
        agent: HsaAgent,
        size: u32,
        queue_type: u32,
    ) -> Result<HsaQueueHandle<'_>, HalError> {
        let mut queue: *mut HsaQueue = std::ptr::null_mut();
        let code = unsafe {
            (self.f_queue_create)(
                agent,
                size,
                queue_type,
                Some(queue_error_cb),
                std::ptr::null_mut(),
                0,
                0,
                &mut queue,
            )
        };
        self.hsa("hsa_queue_create", code)?;
        Ok(HsaQueueHandle {
            rt: self,
            queue,
            faulted: false,
        })
    }

    /// `hsa_signal_create` with `initial_value`; no consumer agents.
    pub fn signal_create(&self, initial_value: i64) -> Result<HsaSignalHandle<'_>, HalError> {
        let mut signal = HsaSignal::default();
        let code =
            unsafe { (self.f_signal_create)(initial_value, 0, std::ptr::null(), &mut signal) };
        self.hsa("hsa_signal_create", code)?;
        Ok(HsaSignalHandle {
            rt: self,
            signal,
            faulted: false,
        })
    }
}

// ---------------------------------------------------------------------------
// RAII guards (fail-stop teardown, same policy as hip_ffi).
// ---------------------------------------------------------------------------

/// Fail-stop teardown contract shared with [`crate::hip_ffi::FailStop`].
pub trait HsaFailStop {
    fn mark_faulted(&mut self);
    fn faulted(&self) -> bool;
}

/// RAII `hsa_queue_destroy` handle.
pub struct HsaQueueHandle<'a> {
    rt: &'a HsaRuntime,
    queue: *mut HsaQueue,
    faulted: bool,
}

impl<'a> HsaQueueHandle<'a> {
    pub fn raw(&self) -> *mut HsaQueue {
        self.queue
    }

    /// The queue's current write index (`hsa_queue_load_write_index_relaxed`).
    /// Single-producer queues only ever move forward, so this is the base
    /// index for the next packet batch.
    pub fn base_write_index(&self) -> u64 {
        unsafe { (self.rt.f_queue_load_write_index_relaxed)(self.queue) }
    }

    /// Ring capacity in packets (`hsa_queue_t.size`, power of two).
    pub fn capacity(&self) -> u32 {
        unsafe { (*self.queue).size }
    }

    /// Doorbell signal handle of this queue (`hsa_queue_t.doorbell_signal`).
    pub fn doorbell_signal(&self) -> HsaSignal {
        unsafe { (*self.queue).doorbell_signal }
    }

    /// Extract ROCm 10.1 `amd_queue_v2_t` / `amd_signal_t` GPU-accessible ring,
    /// `write_dispatch_id`, and hardware Command Processor doorbell MMIO endpoints
    /// for Module #4B autonomous GPU self-enqueue.
    ///
    /// # Safety
    /// Valid only on real ROCr queues whose `doorbell_signal.handle` points to a
    /// live `amd_signal_t` (i.e. not synthetic fake-library unit test queues).
    pub unsafe fn gpu_doorbell_endpoints(&self) -> HsaGpuDoorbellEndpoints {
        let amd_q = self.queue.cast::<AmdQueueV2Prefix>();
        let sig_handle = unsafe { (*self.queue).doorbell_signal.handle };
        let amd_sig = sig_handle as *const AmdSignalPrefix;
        HsaGpuDoorbellEndpoints {
            ring_base_addr: unsafe { (*self.queue).base_address as u64 },
            ring_mask: self.capacity().saturating_sub(1),
            write_dispatch_id_ptr: unsafe { std::ptr::addr_of!((*amd_q).write_dispatch_id) as u64 },
            hardware_doorbell_ptr: unsafe { (*amd_sig).hardware_doorbell_ptr as u64 },
            doorbell_kind: unsafe { (*amd_sig).kind },
        }
    }

    /// Pointer to the AQL packet ring (`hsa_queue_t.base_address`).
    pub fn base_address(&self) -> *mut c_void {
        unsafe { (*self.queue).base_address }
    }

    /// Absolute write index of packet slot `i` of this batch: the slot is
    /// `(base + i) & (capacity - 1)` inside the ring.
    pub fn packet_slot(&self, base: u64, i: u64) -> *mut HsaKernelDispatchPacket {
        let cap = self.capacity() as u64;
        let slot = (base + i) & (cap - 1);
        unsafe { (self.base_address() as *mut u8).add((slot * 64) as usize).cast() }
    }

    /// `hsa_queue_add_write_index_relaxed(queue, inc)` — ring the doorbell.
    /// `hsa.h` documents the `scacq_screl` family as returning the PREVIOUS
    /// write index; callers that need the index load it explicitly
    /// ([`base_write_index`](Self::base_write_index)) instead of trusting the
    /// return value.
    pub fn add_write_index_relaxed(&self, inc: u64) -> u64 {
        unsafe { (self.rt.f_queue_add_write_index_relaxed)(self.queue, inc) }
    }

    /// `hsa_queue_load_read_index_scacquire(queue)` — how far the dispatcher
    /// has consumed (flow control for the producer).
    pub fn load_read_index_scacquire(&self) -> u64 {
        unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) }
    }
}

impl<'a> HsaFailStop for HsaQueueHandle<'a> {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl<'a> Drop for HsaQueueHandle<'a> {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hsa_queue_destroy after a device fault.
        }
        let _ = unsafe { (self.rt.f_queue_destroy)(self.queue) };
    }
}

/// RAII `hsa_signal_destroy` handle.
pub struct HsaSignalHandle<'a> {
    rt: &'a HsaRuntime,
    signal: HsaSignal,
    faulted: bool,
}

impl<'a> HsaSignalHandle<'a> {
    pub fn handle(&self) -> HsaSignal {
        self.signal
    }

    /// `hsa_signal_store_screlease` (returns `void` per hsa.h:1497).
    pub fn store_screlease(&self, value: i64) {
        unsafe { (self.rt.f_signal_store_screlease)(self.signal, value) }
    }

    /// `hsa_signal_wait_scacquire(signal, NE, value, timeout_hint, BLOCKED)`.
    /// Returns the observed signal value.
    pub fn wait_ne(&self, value: i64, timeout_hint: u64) -> i64 {
        unsafe {
            (self.rt.f_signal_wait_scacquire)(
                self.signal,
                HSA_SIGNAL_CONDITION_NE,
                value,
                timeout_hint,
                HSA_WAIT_STATE_BLOCKED,
            )
        }
    }
}

impl<'a> HsaFailStop for HsaSignalHandle<'a> {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl<'a> Drop for HsaSignalHandle<'a> {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hsa_signal_destroy after a device fault.
        }
        let _ = unsafe { (self.rt.f_signal_destroy)(self.signal) };
    }
}

// ---------------------------------------------------------------------------
// Wave 14 Slice A: live HSACO executable, memory slab and AQL dispatcher.
// ---------------------------------------------------------------------------

/// Resolved entry point of one HSACO kernel symbol.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaKernelDescriptor {
    /// `hsa_executable_symbol_get_info(KERNEL_OBJECT)` — the u64 handle the
    /// dispatch packet's `kernel_object` field carries.
    pub kernel_object: u64,
    /// `KERNEL_KERNARG_SEGMENT_SIZE` (bytes; multiple of 16).
    pub kernarg_size: u32,
    /// `KERNEL_GROUP_SEGMENT_SIZE` (bytes per work-group).
    pub group_segment_size: u32,
    /// `KERNEL_PRIVATE_SEGMENT_SIZE` (bytes per work-item).
    pub private_segment_size: u32,
}

/// RAII `hsa_executable_t` over HSACO bytes held in memory:
/// `hsa_code_object_reader_create_from_memory` -> `hsa_executable_create_alt`
/// -> `hsa_executable_load_agent_code_object` -> `hsa_executable_freeze`.
/// Fail-stop teardown: a faulted handle skips both destroy calls.
pub struct HsaExecutableHandle<'a> {
    rt: &'a HsaRuntime,
    agent: HsaAgent,
    executable: HsaExecutable,
    reader: HsaCodeObjectReader,
    /// Kept alive for the executable's lifetime (ROCr references the loaded
    /// code object until `hsa_executable_destroy`); never read back.
    #[allow(dead_code)]
    loaded: HsaLoadedCodeObject,
    faulted: bool,
}

impl<'a> HsaExecutableHandle<'a> {
    /// Create, load and freeze one executable from in-memory HSACO bytes.
    pub fn load(
        rt: &'a HsaRuntime,
        agent: HsaAgent,
        hsaco: &[u8],
    ) -> Result<Self, HalError> {
        let mut reader = HsaCodeObjectReader::default();
        let code = unsafe {
            (rt.f_code_object_reader_create_from_memory)(
                hsaco.as_ptr().cast::<c_void>(),
                hsaco.len(),
                &mut reader,
            )
        };
        rt.hsa("hsa_code_object_reader_create_from_memory", code)?;
        let mut executable = HsaExecutable::default();
        let code = unsafe {
            (rt.f_executable_create_alt)(
                HSA_PROFILE_FULL,
                HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                std::ptr::null(),
                &mut executable,
            )
        };
        rt.hsa("hsa_executable_create_alt", code)?;
        let mut loaded = HsaLoadedCodeObject::default();
        let code = unsafe {
            (rt.f_executable_load_agent_code_object)(
                executable,
                agent,
                reader,
                std::ptr::null(),
                &mut loaded,
            )
        };
        rt.hsa("hsa_executable_load_agent_code_object", code)?;
        let code = unsafe { (rt.f_executable_freeze)(executable, std::ptr::null()) };
        rt.hsa("hsa_executable_freeze", code)?;
        Ok(Self {
            rt,
            agent,
            executable,
            reader,
            loaded,
            faulted: false,
        })
    }

    /// Resolve one kernel symbol. ROCm 10.1 AMD HSACO kernel symbols carry
    /// the `.kd` suffix (e.g. `ferrite_step_advance_v1.kd`); try that first and
    /// fall back to the bare name.
    pub fn resolve_kernel(&self, name: &str) -> Result<HsaKernelDescriptor, HalError> {
        resolve_kernel_raw(self.rt, self.executable, self.agent, name)
    }

    pub fn mark_faulted(&mut self) {
        self.faulted = true;
    }
}

impl<'a> Drop for HsaExecutableHandle<'a> {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip destroys after a device fault.
        }
        let _ = unsafe { (self.rt.f_executable_destroy)(self.executable) };
        let _ = unsafe { (self.rt.f_code_object_reader_destroy)(self.reader) };
    }
}

/// RAII `hsa_amd_memory_pool_allocate` slab: one pre-allocated device buffer
/// for kernargs and control data. `hsa_amd_memory_pool_free` on drop unless
/// faulted.
pub struct HsaMemorySlab<'a> {
    rt: &'a HsaRuntime,
    ptr: *mut c_void,
    size: usize,
    faulted: bool,
}

impl<'a> HsaMemorySlab<'a> {
    /// Allocate `size` bytes from `pool` (rounded up to the pool's
    /// `RUNTIME_ALLOC_ALIGNMENT`) and zero-fill the slab.
    pub fn new(rt: &'a HsaRuntime, pool: HsaMemoryPool, align: usize, size: usize) -> Result<Self, HalError> {
        let align = align.max(1).next_power_of_two();
        let size = crate::arena::align_up(size, align).max(align);
        let ptr = rt.pool_allocate(pool, size)?;
        unsafe { std::ptr::write_bytes(ptr, 0, size) };
        Ok(Self { rt, ptr, size, faulted: false })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_ptr(&self) -> u64 {
        self.ptr as u64
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Host-visible byte slice over the slab (ROCm unified VA: the host may
    /// dereference pool pointers directly).
    ///
    /// # Safety
    /// The caller must ensure no kernel dispatch is in flight that writes
    /// the same bytes (same contract as any host pointer over device VRAM).
    pub unsafe fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.size) }
    }

    /// Safety: mutable counterpart of [`as_slice`](Self::as_slice).
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.size) }
    }

    pub fn mark_faulted(&mut self) {
        self.faulted = true;
    }
}

impl<'a> Drop for HsaMemorySlab<'a> {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hsa_amd_memory_pool_free after a fault.
        }
        let _ = self.rt.pool_free(self.ptr);
    }
}

/// Live HSA-AQL dispatcher on one selected GPU agent: a real
/// `hsa_queue_create` queue, one reusable completion signal and a
/// pre-allocated kernarg-pool slab. `submit_batch` writes N packets into the
/// ring, sets the barrier bit on every packet (in-order sequential execution
/// like a HIP stream), `Release`-stores the packet bodies, rings ONE doorbell
/// with the final write index, and waits on the completion signal
/// fail-stop-style (timeout is an error, not a silent pass).
pub struct HsaLiveAqlDispatcher<'a> {
    rt: &'a HsaRuntime,
    agent: HsaAgent,
    queue: HsaQueueHandle<'a>,
    done: HsaSignalHandle<'a>,
    slab: HsaMemorySlab<'a>,
    faulted: bool,
    /// Geometry kept for `revive` (in-place queue + slab recreation).
    queue_packets: u32,
    slab_bytes: usize,
}

/// Chunk + freeze-detection geometry for the chunked completion wait in
/// `submit_batch`: a 250 ms signal-wait chunk loop, and a read index
/// frozen for `FREEZE_NS` marks the ROCr queue worker dead (observed
/// 2026-12-15 on gfx1201) so the caller revives the queue in ~3 s instead
/// of burning the whole timeout.
const WAIT_CHUNK_NS: u64 = 250_000_000;
const FREEZE_NS: u64 = 3_000_000_000;

impl<'a> HsaLiveAqlDispatcher<'a> {
    /// Create the live queue (`queue_packets`, power of two), the reusable
    /// completion signal and the slab on the agent's fine-grained kernarg
    /// pool. When the pool is not `ACCESSIBLE_BY_ALL`, grant access to the
    /// selected agent plus every CPU agent via `hsa_amd_agents_allow_access`.
    pub fn new(
        rt: &'a HsaRuntime,
        agent: HsaAgent,
        queue_packets: u32,
        slab_bytes: usize,
    ) -> Result<Self, HalError> {
        let queue = rt.queue_create(agent, queue_packets)?;
        let done = rt.signal_create(0)?;
        let (pool, align) = rt.select_kernarg_pool(agent)?;
        let slab = HsaMemorySlab::new(rt, pool, align, slab_bytes)?;
        grant_pool_access(rt, agent, pool, slab.ptr())?;
        Ok(Self { rt, agent, queue, done, slab, faulted: false, queue_packets, slab_bytes })
    }

    /// Revive a dead queue in place: the assignments below release the old
    /// queue + slab through their Drop impls (ROCr queue destroy / pool
    /// free), then a fresh queue and slab are created on the same agent.
    /// ROCm gfx1201 worker-death revival: after the queue worker stops
    /// consuming, fresh doorbells never wake it (observed 2026-12-15); a
    /// fresh queue registration does. Callers must rewrite the slab and
    /// rebuild packets afterwards (the new slab has a new VA).
    pub fn revive(&mut self) -> Result<(), HalError> {
        let agent = self.agent;
        let queue_packets = self.queue_packets;
        let slab_bytes = self.slab_bytes;
        self.queue = self.rt.queue_create(agent, queue_packets)?;
        let (pool, align) = self.rt.select_kernarg_pool(agent)?;
        self.slab = HsaMemorySlab::new(self.rt, pool, align, slab_bytes)?;
        grant_pool_access(self.rt, agent, pool, self.slab.ptr())?;
        self.faulted = false;
        Ok(())
    }

    pub fn agent(&self) -> HsaAgent {
        self.agent
    }

    pub fn queue(&self) -> &HsaQueueHandle<'a> {
        &self.queue
    }

    pub fn done_signal(&self) -> &HsaSignalHandle<'a> {
        &self.done
    }

    /// The pre-allocated device slab (kernargs + control data live here).
    pub fn slab(&self) -> &HsaMemorySlab<'a> {
        &self.slab
    }

    pub fn slab_mut(&mut self) -> &mut HsaMemorySlab<'a> {
        &mut self.slab
    }

    /// Load HSACO bytes into a frozen executable on the selected agent.
    pub fn load_executable(&self, hsaco: &[u8]) -> Result<HsaExecutableHandle<'a>, HalError> {
        HsaExecutableHandle::load(self.rt, self.agent, hsaco)
    }

    /// Publish `packets` into the live ring and ring ONE doorbell:
    /// - base write index = `hsa_queue_load_write_index_relaxed` (the batch
    ///   occupies slots `base .. base + n - 1`),
    /// - every packet body (bytes 4..64) is copied first, then the leading
    ///   32-bit `header|setup` word is `Release`-stored (HSA publish order),
    /// - the completion signal is set ONLY on the final packet,
    /// - the doorbell rings once with increment `n`, so the runtime stores
    ///   `base + n` (the write index one past the last packet = absolute
    ///   index of the last slot + 1) into `doorbell_signal`.
    ///
    /// Then waits on `wait_signal` for `timeout_ns` nanoseconds; a timeout
    /// (observed value still equal to the compare value) is a fail-stop
    /// error and marks the dispatcher faulted.
    pub fn submit_batch(
        &mut self,
        packets: &[HsaKernelDispatchPacket],
        wait_signal: HsaSignal,
        timeout_ns: u64,
    ) -> Result<(), HalError> {
        let n = packets.len();
        assert!(n > 0, "submit_batch needs at least one packet");
        let cap = self.queue.capacity() as usize;
        if n > cap {
            return Err(HalError::ArenaOom {
                requested: n,
                remaining: cap,
            });
        }
        let base = self.queue.base_write_index();
        let done_bits = wait_signal.handle;
        // Reset the reusable completion signal BEFORE publishing: ROCr
        // stores -1 on completion, so a stale -1 from a previous batch
        // would pass the next wait immediately (false success). The reset
        // is race-free after `wait_drained`: ROCr stores the completion
        // signal before advancing the read index, so a drained batch's
        // stores have all landed by the time the caller submits again.
        unsafe { (self.rt.f_signal_store_screlease)(wait_signal, 0) };
        // Flow control: the ring holds `cap` packets; the batch must fit in
        // the free slots or it overwrites packets the worker has not
        // consumed yet (observed 2026-12-15: repeated 208-packet republishes
        // wrapped the 1024-slot ring and stalled the chain permanently).
        let inflight = base.wrapping_sub(self.queue.load_read_index_scacquire());
        if inflight + n as u64 > cap as u64 {
            return Err(HalError::ArenaOom {
                requested: (inflight + n as u64) as usize,
                remaining: (cap as u64 - inflight) as usize,
            });
        }
        for (i, packet) in packets.iter().enumerate() {
            let dst = self.queue.packet_slot(base, i as u64);
            unsafe {
                // 1. Body first: bytes 4..64 (everything after header|setup),
                //    with the completion signal ONLY on the final packet.
                std::ptr::copy_nonoverlapping(
                    (std::ptr::from_ref(packet) as *const u8).add(4),
                    (dst as *mut u8).add(4),
                    std::mem::size_of::<HsaKernelDispatchPacket>() - 4,
                );
                if i + 1 == n {
                    (*dst).completion_signal = done_bits;
                }
                // 2. Release store of the leading header|setup word publishes
                //    the body to the hardware dispatcher.
                let header_setup =
                    u32::from(packet.header) | (u32::from(packet.setup) << 16);
                (*dst.cast::<AtomicU32>()).store(header_setup, Ordering::Release);
            }
        }
        // 3. ONE doorbell ring for the whole batch: increment n moves the
        //    write index to base + n; ROCr stores that value into
        //    queue->doorbell_signal (hsa.h: the signal "indicates the ID of
        //    a packet that is ready to be processed" = the new write index).
        self.queue.add_write_index_relaxed(n as u64);
        // 4. Fail-stop wait on the PASSED completion signal. ROCr 10.1
        //    stores -1 into the completion signal on packet completion
        //    (observed 2026-12-15), so any observed value != 0 means
        //    completion. `wait_signal` is reusable: it was reset to 0
        //    before publishing (above), so a stale -1 cannot pass this
        //    wait.
        // 4. Wait on the batch's own completion signal in chunks. A dead
        //    worker (read index frozen for FREEZE_NS) exits early so the
        //    caller can revive the queue; a healthy slow chain keeps
        //    advancing rptr and resets the freeze timer. ROCr stores -1 on
        //    completion, so "observed != 0" is the completion test.
        let deadline = std::time::Instant::now() + std::time::Duration::from_nanos(timeout_ns);
        let mut last_rptr = self.queue.load_read_index_scacquire();
        let mut frozen = std::time::Instant::now();
        let observed = loop {
            let obs = self.rt.signal_wait_ne(wait_signal, 0, WAIT_CHUNK_NS);
            if obs != 0 {
                break obs;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                break obs;
            }
            let rptr = self.queue.load_read_index_scacquire();
            if rptr != last_rptr {
                last_rptr = rptr;
                frozen = now;
            } else if frozen.elapsed() >= std::time::Duration::from_nanos(FREEZE_NS) {
                break obs; // frozen worker => let the caller revive
            }
        };
        if observed == 0 {
            self.faulted = true;
            self.queue.mark_faulted();
            return Err(HalError::Hip {
                op: "hsa_signal_wait_scacquire (completion timeout)",
                code: -1,
            });
        }
        // 5. Drain confirmation: the completion signal can fire while the
        //    worker's read index still lags; flow control needs the read
        //    index to cover the batch before the next publish.
        self.wait_drained(base, n as u64, timeout_ns)?;
        Ok(())
    }

    /// Confirm the queue worker consumed through `base + n` packets
    /// (`hsa_queue_load_read_index_scacquire >= base + n`), polling up to
    /// `timeout_ns`. A completion signal can fire while the worker's read
    /// index still lags (observed 2026-12-15); the read index is the
    /// authoritative drain proof for flow control.
    pub fn wait_drained(&self, base: u64, n: u64, timeout_ns: u64) -> Result<(), HalError> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_nanos(timeout_ns);
        loop {
            if self.queue.load_read_index_scacquire() >= base + n {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err(HalError::Hip {
                    op: "wait_drained (read-index lag timeout)",
                    code: -1,
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    pub fn mark_faulted(&mut self) {
        self.faulted = true;
        self.queue.mark_faulted();
        self.done.mark_faulted();
        self.slab.mark_faulted();
    }

    pub fn faulted(&self) -> bool {
        self.faulted
    }
}

impl<'a> Drop for HsaLiveAqlDispatcher<'a> {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip every release call after a device fault.
        }
        // done/queue/slab handles destroy themselves (they are not faulted).
    }
}

// ---------------------------------------------------------------------------
// Shared internal helpers + Owned (Arc<HsaRuntime>-backed) PassTape types.
// ---------------------------------------------------------------------------

fn resolve_kernel_raw(
    rt: &HsaRuntime,
    executable: HsaExecutable,
    agent: HsaAgent,
    name: &str,
) -> Result<HsaKernelDescriptor, HalError> {
    let mut last_err: HalError = HalError::DeviceNotFound;
    let candidates = if name.ends_with(".kd") {
        [name.to_owned(), name.trim_end_matches(".kd").to_owned()]
    } else {
        [format!("{name}.kd"), name.to_owned()]
    };
    for candidate in candidates {
        let c_name =
            std::ffi::CString::new(candidate.as_str()).map_err(|_| HalError::DeviceNotFound)?;
        let mut symbol = HsaExecutableSymbol::default();
        let code = unsafe {
            (rt.f_executable_get_symbol_by_name)(
                executable,
                c_name.as_ptr(),
                &agent,
                &mut symbol,
            )
        };
        match rt.hsa("hsa_executable_get_symbol_by_name", code) {
            Ok(_) => {}
            Err(e) => {
                last_err = e;
                continue;
            }
        }
        let mut kind: u32 = 0;
        rt.symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &mut kind)?;
        if kind != HSA_SYMBOL_KIND_KERNEL {
            last_err = HalError::DeviceNotFound;
            continue;
        }
        let mut kernel_object: u64 = 0;
        let mut kernarg_size: u32 = 0;
        let mut group_segment_size: u32 = 0;
        let mut private_segment_size: u32 = 0;
        rt.symbol_get_info(
            symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
            &mut kernel_object,
        )?;
        rt.symbol_get_info(
            symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
            &mut kernarg_size,
        )?;
        rt.symbol_get_info(
            symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
            &mut group_segment_size,
        )?;
        rt.symbol_get_info(
            symbol,
            HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
            &mut private_segment_size,
        )?;
        return Ok(HsaKernelDescriptor {
            kernel_object,
            kernarg_size,
            group_segment_size,
            private_segment_size,
        });
    }
    Err(last_err)
}

fn grant_pool_access(
    rt: &HsaRuntime,
    agent: HsaAgent,
    pool: HsaMemoryPool,
    ptr: *mut c_void,
) -> Result<(), HalError> {
    if !rt.pool_accessible_by_all(pool)? {
        let mut grant: Vec<HsaAgent> = vec![agent];
        grant.extend(rt.cpu_agents()?);
        rt.agents_allow_access(&grant, ptr)?;
    }
    Ok(())
}

/// Owned (`Arc<HsaRuntime>`-backed) frozen `hsa_executable_t` with fail-stop
/// teardown shared via `faulted: Arc<AtomicBool>`.
///
/// Remember: ROCr requires `hsa_executable` creation to happen BEFORE
/// `hsa_queue_create`.
pub struct OwnedHsaExecutable {
    rt: Arc<HsaRuntime>,
    agent: HsaAgent,
    executable: HsaExecutable,
    reader: HsaCodeObjectReader,
    #[allow(dead_code)]
    loaded: HsaLoadedCodeObject,
    faulted: Arc<AtomicBool>,
}

impl OwnedHsaExecutable {
    /// Load and freeze one code object on `agent`. Accepts raw `\x7fELF` code
    /// objects or `__CLANG_OFFLOAD_BUNDLE__` fat binaries (extracting `gfx1201`).
    pub fn load(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        hsaco: &[u8],
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        let code_obj = if hsaco.starts_with(b"__CLANG_OFFLOAD_BUNDLE__")
            || hsaco.starts_with(b"CCOB")
        {
            crate::aql_code::extract_gfx1201_code_object(hsaco)?
        } else {
            hsaco
        };

        let mut reader = HsaCodeObjectReader::default();
        let code = unsafe {
            (rt.f_code_object_reader_create_from_memory)(
                code_obj.as_ptr().cast::<c_void>(),
                code_obj.len(),
                &mut reader,
            )
        };
        rt.hsa("hsa_code_object_reader_create_from_memory", code)?;

        let mut executable = HsaExecutable::default();
        let code = unsafe {
            (rt.f_executable_create_alt)(
                HSA_PROFILE_FULL,
                HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                std::ptr::null(),
                &mut executable,
            )
        };
        if let Err(e) = rt.hsa("hsa_executable_create_alt", code) {
            let _ = unsafe { (rt.f_code_object_reader_destroy)(reader) };
            return Err(e);
        }

        let mut loaded = HsaLoadedCodeObject::default();
        let code = unsafe {
            (rt.f_executable_load_agent_code_object)(
                executable,
                agent,
                reader,
                std::ptr::null(),
                &mut loaded,
            )
        };
        if let Err(e) = rt.hsa("hsa_executable_load_agent_code_object", code) {
            let _ = unsafe { (rt.f_executable_destroy)(executable) };
            let _ = unsafe { (rt.f_code_object_reader_destroy)(reader) };
            return Err(e);
        }

        let code = unsafe { (rt.f_executable_freeze)(executable, std::ptr::null()) };
        if let Err(e) = rt.hsa("hsa_executable_freeze", code) {
            let _ = unsafe { (rt.f_executable_destroy)(executable) };
            let _ = unsafe { (rt.f_code_object_reader_destroy)(reader) };
            return Err(e);
        }

        Ok(Self {
            rt,
            agent,
            executable,
            reader,
            loaded,
            faulted,
        })
    }

    pub fn handle(&self) -> u64 {
        self.executable.handle
    }

    pub fn agent(&self) -> HsaAgent {
        self.agent
    }

    pub fn resolve_kernel(&self, name: &str) -> Result<HsaKernelDescriptor, HalError> {
        resolve_kernel_raw(&self.rt, self.executable, self.agent, name)
    }

    pub fn mark_faulted(&self) {
        self.faulted.store(true, Ordering::Release);
    }

    pub fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }
}

impl Drop for OwnedHsaExecutable {
    fn drop(&mut self) {
        if self.faulted.load(Ordering::Acquire) {
            return; // fail-stop: skip destroys after a device fault.
        }
        let _ = unsafe { (self.rt.f_executable_destroy)(self.executable) };
        let _ = unsafe { (self.rt.f_code_object_reader_destroy)(self.reader) };
    }
}

/// One compiled kernel dispatch step used to build an [`OwnedAqlPassTape`].
#[derive(Clone, Debug)]
pub struct AqlCompiledStep<'a> {
    pub kernel_object: u64,
    pub meta: &'a HsaKernelMeta,
    pub explicit_args: Vec<Vec<u8>>,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_lds: u32,
    pub barrier: bool,
}

/// Pre-compiled, self-contained HSA AQL dispatch tape owning its 64-byte-aligned
/// kernarg pool allocation and dispatch packet templates.
pub struct OwnedAqlPassTape {
    packets: Vec<HsaKernelDispatchPacket>,
    step_names: Vec<String>,
    rt: Arc<HsaRuntime>,
    kernarg_ptr: *mut u8,
    kernarg_bytes: usize,
    hdp_flush: *mut u32,
    faulted: Arc<AtomicBool>,
}

// SAFETY: OwnedAqlPassTape owns an immutable compiled pool allocation (written
// once and flushed before construction finishes) plus an Arc<HsaRuntime> handle.
unsafe impl Send for OwnedAqlPassTape {}
unsafe impl Sync for OwnedAqlPassTape {}

impl OwnedAqlPassTape {
    /// Compile `steps` into a contiguous 64B-aligned kernarg slab inside `pool`
    /// and pre-built `HsaKernelDispatchPacket` templates:
    /// - Packet 0 acquires at `SYSTEM` scope (`2`),
    /// - Intermediate packets acquire & release at `AGENT` scope (`1`),
    /// - Packet `N-1` releases at `SYSTEM` scope (`2`),
    /// - `private_segment_size = meta.private_size`,
    /// - `group_segment_size = meta.group_size + dynamic_lds`,
    /// - Exact `HSA_PACKET_HEADER_BARRIER` bit from `step.barrier`,
    /// - `_mm_sfence()` + HDP flush (write 1 + read back) when `hdp_flush` is non-null.
    pub fn compile(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        pool: HsaMemoryPool,
        pool_align: usize,
        hdp_flush: *mut u32,
        steps: &[AqlCompiledStep<'_>],
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        Self::compile_with_fence_mode(
            rt, agent, pool, pool_align, hdp_flush, steps, faulted, false, false,
        )
    }

    /// Compile `steps` into a contiguous 64B-aligned kernarg slab inside `pool`
    /// and pre-built `HsaKernelDispatchPacket` templates with optional fence
    /// elision:
    /// - `chained_no_acq = true`: packet 0 keeps `acq = SYSTEM`, packets `1..N`
    ///   emit `acq = NONE`.
    /// - `no_intermediate_rel = true`: packets `0..N-1` emit `rel = NONE`
    ///   (safe on write-through GL1->GL2 architectures when every packet sets
    ///   `barrier = 1` and the next packet keeps `acq = AGENT`), while the
    ///   final packet `N-1` retains `rel = SYSTEM`.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_fence_mode(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        pool: HsaMemoryPool,
        pool_align: usize,
        hdp_flush: *mut u32,
        steps: &[AqlCompiledStep<'_>],
        faulted: Arc<AtomicBool>,
        chained_no_acq: bool,
        no_intermediate_rel: bool,
    ) -> Result<Self, HalError> {
        if steps.is_empty() {
            return Err(HalError::InvalidInput {
                op: "OwnedAqlPassTape::compile",
                msg: "pass tape requires at least one step".to_owned(),
            });
        }

        let mut offsets = Vec::with_capacity(steps.len());
        let mut total_bytes: usize = 0;
        let mut max_slot_bytes: usize = 64;
        for step in steps {
            if step.meta.dynamic_stack {
                return Err(HalError::InvalidInput {
                    op: "OwnedAqlPassTape::compile",
                    msg: format!(
                        "kernel {} uses dynamic stack, which direct AQL does not size",
                        step.meta.symbol
                    ),
                });
            }
            let bx = u16::try_from(step.block[0]).map_err(|_| HalError::InvalidInput {
                op: "OwnedAqlPassTape::compile",
                msg: "block.x exceeds u16".to_owned(),
            })?;
            let by = u16::try_from(step.block[1]).map_err(|_| HalError::InvalidInput {
                op: "OwnedAqlPassTape::compile",
                msg: "block.y exceeds u16".to_owned(),
            })?;
            let bz = u16::try_from(step.block[2]).map_err(|_| HalError::InvalidInput {
                op: "OwnedAqlPassTape::compile",
                msg: "block.z exceeds u16".to_owned(),
            })?;
            let threads = u64::from(bx) * u64::from(by) * u64::from(bz);
            if threads == 0 || threads > 1024 {
                return Err(HalError::InvalidInput {
                    op: "OwnedAqlPassTape::compile",
                    msg: format!("invalid workgroup size {threads} (expected 1..=1024)"),
                });
            }
            let slot_bytes = align_up((step.meta.kernarg_size as usize).max(1), 64);
            offsets.push((total_bytes, slot_bytes));
            total_bytes = total_bytes.checked_add(slot_bytes).ok_or_else(|| {
                HalError::ArenaOom {
                    requested: usize::MAX,
                    remaining: 0,
                }
            })?;
            max_slot_bytes = max_slot_bytes.max(slot_bytes);
        }

        let eff_align = pool_align.max(64).next_power_of_two();
        let alloc_bytes = align_up(total_bytes, eff_align).max(eff_align);
        let raw_ptr = rt.pool_allocate(pool, alloc_bytes)?;
        let ptr = raw_ptr.cast::<u8>();

        if let Err(e) = grant_pool_access(&rt, agent, pool, raw_ptr) {
            if !faulted.load(Ordering::Acquire) {
                let _ = rt.pool_free(raw_ptr);
            }
            return Err(e);
        }

        unsafe { std::ptr::write_bytes(ptr, 0, alloc_bytes) };

        let n = steps.len();
        let mut packets = Vec::with_capacity(n);
        let mut step_names = Vec::with_capacity(n);
        let mut scratch = vec![0u8; max_slot_bytes];

        for (i, step) in steps.iter().enumerate() {
            step_names.push(step.meta.symbol.trim_end_matches(".kd").to_owned());
            let (slot_off, slot_bytes) = offsets[i];
            let arg_slices: Vec<&[u8]> = step.explicit_args.iter().map(Vec::as_slice).collect();
            let dst_slice = &mut scratch[..slot_bytes];
            if let Err(e) = pack_kernargs(
                step.meta,
                &arg_slices,
                step.grid,
                step.block,
                step.dynamic_lds,
                dst_slice,
            ) {
                if !faulted.load(Ordering::Acquire) {
                    let _ = rt.pool_free(raw_ptr);
                }
                return Err(e);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(dst_slice.as_ptr(), ptr.add(slot_off), slot_bytes);
            }

            let acq = if i == 0 {
                HSA_FENCE_SCOPE_SYSTEM
            } else if chained_no_acq {
                HSA_FENCE_SCOPE_NONE
            } else {
                HSA_FENCE_SCOPE_AGENT
            };
            let rel = if i + 1 == n {
                HSA_FENCE_SCOPE_SYSTEM
            } else if no_intermediate_rel {
                HSA_FENCE_SCOPE_NONE
            } else {
                HSA_FENCE_SCOPE_AGENT
            };
            let mut header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
            if step.barrier {
                header |= HSA_PACKET_HEADER_BARRIER;
            }
            header |= (acq & 0x3) << 9;
            header |= (rel & 0x3) << 11;

            let dims: u16 = if step.grid[2] > 1 || step.block[2] > 1 {
                3
            } else if step.grid[1] > 1 || step.block[1] > 1 {
                2
            } else {
                1
            };

            let grid_x = step.grid[0].checked_mul(step.block[0]);
            let grid_y = step.grid[1].checked_mul(step.block[1]);
            let grid_z = step.grid[2].checked_mul(step.block[2]);
            let group_seg = step.meta.group_size.checked_add(step.dynamic_lds);
            let (Some(gx), Some(gy), Some(gz), Some(gsz)) = (grid_x, grid_y, grid_z, group_seg)
            else {
                if !faulted.load(Ordering::Acquire) {
                    let _ = rt.pool_free(raw_ptr);
                }
                return Err(HalError::InvalidInput {
                    op: "OwnedAqlPassTape::compile",
                    msg: format!("grid or LDS overflow for {}", step.meta.symbol),
                });
            };

            packets.push(HsaKernelDispatchPacket {
                header,
                setup: dims,
                workgroup_size_x: step.block[0] as u16,
                workgroup_size_y: step.block[1] as u16,
                workgroup_size_z: step.block[2] as u16,
                reserved0: 0,
                grid_size_x: gx,
                grid_size_y: gy,
                grid_size_z: gz,
                private_segment_size: step.meta.private_size,
                group_segment_size: gsz,
                kernel_object: step.kernel_object,
                kernarg_address: (ptr as u64) + slot_off as u64,
                reserved2: 0,
                completion_signal: 0,
            });
        }

        // Flush host WC buffers + card HDP before any doorbell can announce these kernargs.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
        #[cfg(not(target_arch = "x86_64"))]
        std::sync::atomic::fence(Ordering::SeqCst);

        if !hdp_flush.is_null() {
            unsafe {
                std::ptr::write_volatile(hdp_flush, 1);
                let _ = std::ptr::read_volatile(hdp_flush);
            }
        }

        Ok(Self {
            packets,
            step_names,
            rt,
            kernarg_ptr: ptr,
            kernarg_bytes: alloc_bytes,
            hdp_flush,
            faulted,
        })
    }

    pub fn packets(&self) -> &[HsaKernelDispatchPacket] {
        &self.packets
    }

    pub fn step_names(&self) -> &[String] {
        &self.step_names
    }

    pub fn len(&self) -> usize {
        self.packets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }

    pub fn kernarg_ptr(&self) -> *const u8 {
        self.kernarg_ptr
    }

    pub fn kernarg_bytes(&self) -> usize {
        self.kernarg_bytes
    }

    pub fn hdp_flush(&self) -> *mut u32 {
        self.hdp_flush
    }

    pub fn mark_faulted(&self) {
        self.faulted.store(true, Ordering::Release);
    }
}

impl Drop for OwnedAqlPassTape {
    fn drop(&mut self) {
        if self.faulted.load(Ordering::Acquire) || self.kernarg_ptr.is_null() {
            return;
        }
        let _ = self.rt.pool_free(self.kernarg_ptr.cast());
    }
}

/// Default AQL queue capacity for [`OwnedAqlTapeDispatcher`].
pub const OWNED_AQL_QUEUE_CAPACITY: u32 = 4096;

/// Owned (`Arc<HsaRuntime>`-backed) live HSA AQL pass-tape dispatcher.
///
/// Must be constructed AFTER loading executables (ROCr invariant:
/// `hsa_executable` creation before `hsa_queue_create`).
pub struct OwnedAqlTapeDispatcher {
    rt: Arc<HsaRuntime>,
    agent: HsaAgent,
    queue: *mut HsaQueue,
    done_signal: HsaSignal,
    mid_signal: Option<HsaSignal>,
    wr: u64,
    rd: u64,
    inflight: Option<(u64, u64)>,
    faulted: Arc<AtomicBool>,
}

unsafe impl Send for OwnedAqlTapeDispatcher {}
unsafe impl Sync for OwnedAqlTapeDispatcher {}

impl OwnedAqlTapeDispatcher {
    /// Create a dispatcher on `agent` with the default 4096-packet ring.
    pub fn new(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        Self::with_capacity(rt, agent, OWNED_AQL_QUEUE_CAPACITY, faulted)
    }

    /// Create a dispatcher on `agent` with an explicit power-of-two ring capacity.
    pub fn with_capacity(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        capacity: u32,
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        if !capacity.is_power_of_two() || capacity == 0 {
            return Err(HalError::InvalidInput {
                op: "OwnedAqlTapeDispatcher::with_capacity",
                msg: format!("queue capacity {capacity} must be a non-zero power of two"),
            });
        }
        let mut queue: *mut HsaQueue = std::ptr::null_mut();
        let code = unsafe {
            (rt.f_queue_create)(
                agent,
                capacity,
                HSA_QUEUE_TYPE_SINGLE,
                Some(queue_error_cb),
                std::ptr::null_mut(),
                0,
                0,
                &mut queue,
            )
        };
        rt.hsa("hsa_queue_create", code)?;

        let mut done_signal = HsaSignal::default();
        let code = unsafe { (rt.f_signal_create)(0, 0, std::ptr::null(), &mut done_signal) };
        if let Err(e) = rt.hsa("hsa_signal_create", code) {
            let _ = unsafe { (rt.f_queue_destroy)(queue) };
            return Err(e);
        }

        let wr = unsafe { (rt.f_queue_load_write_index_relaxed)(queue) };
        let rd = unsafe { (rt.f_queue_load_read_index_scacquire)(queue) };

        Ok(Self {
            rt,
            agent,
            queue,
            done_signal,
            mid_signal: None,
            wr,
            rd,
            inflight: None,
            faulted,
        })
    }

    pub fn agent(&self) -> HsaAgent {
        self.agent
    }

    pub fn queue_capacity(&self) -> u32 {
        unsafe { (*self.queue).size }
    }

    pub fn write_index(&self) -> u64 {
        self.wr
    }

    pub fn done_signal(&self) -> HsaSignal {
        self.done_signal
    }

    pub fn mark_faulted(&self) {
        self.faulted.store(true, Ordering::Release);
    }

    pub fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// Ring `reserve()` flow control: waits until `n` slots are free in the ring
    /// without `sleep(1ms)` polling.
    fn reserve(&mut self, n: u64, timeout_ns: u64) -> Result<u64, HalError> {
        let cap = u64::from(self.queue_capacity());
        if n > cap {
            return Err(HalError::ArenaOom {
                requested: n as usize,
                remaining: cap as usize,
            });
        }
        let base = self.wr;
        if base.wrapping_add(n).wrapping_sub(self.rd) > cap {
            let deadline = std::time::Instant::now() + std::time::Duration::from_nanos(timeout_ns);
            let mut spins: u32 = 0;
            loop {
                self.rd = unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) };
                if base.wrapping_add(n).wrapping_sub(self.rd) <= cap {
                    break;
                }
                if self.is_faulted() {
                    return Err(HalError::Hip {
                        op: "OwnedAqlTapeDispatcher::reserve (faulted)",
                        code: -1,
                    });
                }
                if std::time::Instant::now() >= deadline {
                    self.mark_faulted();
                    return Err(HalError::Hip {
                        op: "OwnedAqlTapeDispatcher::reserve (ring full timeout)",
                        code: -1,
                    });
                }
                spins = spins.wrapping_add(1);
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Ok(base)
    }

    /// Returns `true` when an async pass tape submission is currently in flight.
    pub const fn has_inflight(&self) -> bool {
        self.inflight.is_some()
    }

    /// Submit `tape` asynchronously onto the live HSA queue without waiting for
    /// completion. Call [`Self::wait_inflight_tape`] before consuming GPU outputs.
    pub fn submit_pass_tape_async(
        &mut self,
        tape: &OwnedAqlPassTape,
        timeout_ns: u64,
    ) -> Result<(), HalError> {
        self.submit_pass_tape_async_with_mid(tape, None, timeout_ns)
    }

    /// Submit `tape` asynchronously in ONE zero-bubble doorbell ring, optionally
    /// attaching `self.mid_signal` (with `SYSTEM` release fence scope) to packet
    /// `mid_pkt_idx` so the host can wake via [`Self::wait_mid_signal`] as soon
    /// as intermediate outputs (e.g. Layer-35 DFlash2 taps) are coherent in VRAM
    /// while the remaining packets keep executing uninterrupted on the GPU.
    pub fn submit_pass_tape_async_with_mid(
        &mut self,
        tape: &OwnedAqlPassTape,
        mid_pkt_idx: Option<usize>,
        timeout_ns: u64,
    ) -> Result<(), HalError> {
        if self.is_faulted() {
            return Err(HalError::Hip {
                op: "OwnedAqlTapeDispatcher::submit_pass_tape_async (already faulted)",
                code: -1,
            });
        }
        if self.inflight.is_some() {
            self.wait_inflight_tape(timeout_ns)?;
        }
        let packets = tape.packets();
        let n = packets.len();
        if n == 0 {
            return Ok(());
        }

        let base = self.reserve(n as u64, timeout_ns)?;
        let cap = u64::from(self.queue_capacity());
        let mask = cap - 1;
        let ring_base = unsafe { (*self.queue).base_address.cast::<u8>() };
        let done_handle = self.done_signal.handle;
        let mid_idx = mid_pkt_idx.filter(|&idx| idx + 1 < n);
        let mid_handle = if mid_idx.is_some() {
            if self.mid_signal.is_none() {
                let mut sig = HsaSignal::default();
                let code = unsafe { (self.rt.f_signal_create)(0, 0, std::ptr::null(), &mut sig) };
                self.rt.hsa("hsa_signal_create(mid)", code)?;
                self.mid_signal = Some(sig);
            }
            let sig = self.mid_signal.unwrap();
            unsafe { (self.rt.f_signal_store_screlease)(sig, 0) };
            sig.handle
        } else {
            0
        };

        unsafe { (self.rt.f_signal_store_screlease)(self.done_signal, 0) };

        for (i, packet) in packets.iter().enumerate() {
            let slot_idx = (base + i as u64) & mask;
            let dst = unsafe {
                ring_base
                    .add((slot_idx * 64) as usize)
                    .cast::<HsaKernelDispatchPacket>()
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(packet).cast::<u8>().add(4),
                    dst.cast::<u8>().add(4),
                    std::mem::size_of::<HsaKernelDispatchPacket>() - 4,
                );
                let mut hdr = packet.header;
                if Some(i) == mid_idx {
                    (*dst).completion_signal = mid_handle;
                    // Force SYSTEM release scope so intermediate writes are
                    // globally visible to host + aux HIP streams on wakeup.
                    hdr = (hdr & !(0x3u16 << 11)) | ((HSA_FENCE_SCOPE_SYSTEM & 0x3) << 11);
                } else if i + 1 == n {
                    (*dst).completion_signal = done_handle;
                }
                let header_setup = u32::from(hdr) | (u32::from(packet.setup) << 16);
                (*dst.cast::<AtomicU32>()).store(header_setup, Ordering::Release);
            }
        }

        let next_wr = base + n as u64;
        self.rt
            .queue_store_write_index_screlease(self.queue, next_wr)?;
        self.wr = next_wr;
        let doorbell = unsafe { (*self.queue).doorbell_signal };
        self.rt
            .signal_store_relaxed(doorbell, (next_wr - 1) as i64);
        self.inflight = Some((base, next_wr));
        Ok(())
    }

    /// Wait for the mid-tape completion signal armed by
    /// [`Self::submit_pass_tape_async_with_mid`] while the tail of the tape
    /// continues executing asynchronously on the GPU.
    pub fn wait_mid_signal(&mut self, timeout_ns: u64) -> Result<(), HalError> {
        let Some(mid_sig) = self.mid_signal else {
            return Ok(());
        };
        if self.inflight.is_none() {
            return Ok(());
        }
        let submit_t0 = std::time::Instant::now();
        let deadline = submit_t0 + std::time::Duration::from_nanos(timeout_ns);
        let observed = loop {
            let now = std::time::Instant::now();
            let remaining_ns = deadline
                .saturating_duration_since(now)
                .as_nanos()
                .min(u128::from(WAIT_CHUNK_NS)) as u64;
            let obs = self
                .rt
                .signal_wait_ne(mid_sig, 0, remaining_ns.max(1));
            if obs != 0 {
                break obs;
            }
            if std::time::Instant::now() >= deadline {
                break obs;
            }
        };
        if observed == 0 {
            self.mark_faulted();
            return Err(HalError::Hip {
                op: "hsa_signal_wait_scacquire (mid_signal timeout)",
                code: -1,
            });
        }
        Ok(())
    }

    /// Wait for any in-flight async tape submission (`submit_pass_tape_async`)
    /// to complete via `hsa_signal_wait_scacquire`.
    pub fn wait_inflight_tape(&mut self, timeout_ns: u64) -> Result<(), HalError> {
        self.wait_inflight_with_names(timeout_ns, None)
    }

    fn wait_inflight_with_names(
        &mut self,
        timeout_ns: u64,
        step_names: Option<&[String]>,
    ) -> Result<(), HalError> {
        let Some((base, next_wr)) = self.inflight.take() else {
            return Ok(());
        };
        let n = (next_wr - base) as usize;
        let submit_t0 = std::time::Instant::now();
        let deadline = submit_t0 + std::time::Duration::from_nanos(timeout_ns);
        let mut last_rptr = unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) };
        let mut frozen = submit_t0;
        let mut stall_warned = false;
        const STALL_WARN_NS: u64 = 5_000_000_000;
        let step_at_rptr = |rptr: u64| -> (usize, &str) {
            if rptr >= base && rptr < next_wr {
                let idx = (rptr - base) as usize;
                let name = step_names
                    .and_then(|s| s.get(idx))
                    .map(String::as_str)
                    .unwrap_or("?");
                (idx, name)
            } else {
                (n, "<past-end>")
            }
        };
        let observed = loop {
            let now = std::time::Instant::now();
            let remaining_ns = deadline
                .saturating_duration_since(now)
                .as_nanos()
                .min(u128::from(WAIT_CHUNK_NS)) as u64;
            let obs = self
                .rt
                .signal_wait_ne(self.done_signal, 0, remaining_ns.max(1));
            if obs != 0 {
                break obs;
            }
            let now = std::time::Instant::now();
            let rptr = unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) };
            if rptr != last_rptr {
                last_rptr = rptr;
                frozen = now;
                stall_warned = false;
            } else if !stall_warned
                && frozen.elapsed() >= std::time::Duration::from_nanos(STALL_WARN_NS)
            {
                let (idx, kname) = step_at_rptr(rptr);
                eprintln!(
                    "[ferrite-aql] stall >5s (continuing wait): base={base} wr={next_wr} rptr={rptr} step={idx}/{n} kernel={kname}"
                );
                stall_warned = true;
            }
            if now >= deadline {
                break obs;
            }
        };
        if observed == 0 {
            let rptr = unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) };
            let (idx, kname) = step_at_rptr(rptr);
            eprintln!(
                "[ferrite-aql] completion timeout after {:.1}s: base={base} wr={next_wr} rptr={rptr} step={idx}/{n} kernel={kname}",
                submit_t0.elapsed().as_secs_f64(),
            );
            self.mark_faulted();
            return Err(HalError::Hip {
                op: "hsa_signal_wait_scacquire (completion timeout)",
                code: -1,
            });
        }
        Ok(())
    }

    /// Replay `tape` onto the live HSA queue and wait for completion.
    pub fn submit_pass_tape(
        &mut self,
        tape: &OwnedAqlPassTape,
        timeout_ns: u64,
    ) -> Result<(), HalError> {
        self.submit_pass_tape_async(tape, timeout_ns)?;
        self.wait_inflight_with_names(timeout_ns, Some(tape.step_names()))
    }
}

impl Drop for OwnedAqlTapeDispatcher {
    fn drop(&mut self) {
        if self.faulted.load(Ordering::Acquire) {
            return; // fail-stop: skip teardown after any fault/timeout.
        }
        if let Some(mid_sig) = self.mid_signal {
            let _ = unsafe { (self.rt.f_signal_destroy)(mid_sig) };
        }
        let _ = unsafe { (self.rt.f_signal_destroy)(self.done_signal) };
        let _ = unsafe { (self.rt.f_queue_destroy)(self.queue) };
    }
}

/// Owned RAII `hsa_amd_memory_pool_allocate` slab with fail-stop teardown.
pub struct OwnedHsaPoolSlab {
    rt: Arc<HsaRuntime>,
    ptr: *mut c_void,
    size: usize,
    faulted: Arc<AtomicBool>,
}

unsafe impl Send for OwnedHsaPoolSlab {}

impl OwnedHsaPoolSlab {
    pub fn allocate(
        rt: Arc<HsaRuntime>,
        pool: HsaMemoryPool,
        align: usize,
        size: usize,
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        let align = align.max(1).next_power_of_two();
        let bytes = align_up(size, align).max(align);
        let ptr = rt.pool_allocate(pool, bytes)?;
        unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
        Ok(Self {
            rt,
            ptr,
            size: bytes,
            faulted,
        })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for OwnedHsaPoolSlab {
    fn drop(&mut self) {
        if self.faulted.load(Ordering::Acquire) {
            return;
        }
        let _ = self.rt.pool_free(self.ptr);
    }
}

/// Pure ring flow-control budget check for autonomous AQL submission.
///
/// Returns `Ok(true)` when `reserved_packets` AQL slots (the seed packet plus
/// every GPU-self-enqueued packet it chains) fit in the ring right now,
/// `Ok(false)` when the caller must wait for the CP `read_idx` to advance.
/// Fails closed with [`HalError::ArenaOom`] when `reserved_packets` is zero or
/// exceeds the whole ring capacity (a reservation that can never be satisfied).
///
/// `inflight = write_idx.wrapping_sub(read_idx)` stays correct across the
/// `u64` index wrap because HSA queue indices are monotonic modulo `2^64`.
pub fn validate_autonomous_ring_budget(
    capacity: u32,
    write_idx: u64,
    read_idx: u64,
    reserved_packets: u64,
) -> Result<bool, HalError> {
    if reserved_packets == 0 || reserved_packets > capacity as u64 {
        return Err(HalError::ArenaOom {
            requested: reserved_packets as usize,
            remaining: capacity as usize,
        });
    }
    let inflight = write_idx.wrapping_sub(read_idx);
    Ok(inflight.saturating_add(reserved_packets) <= capacity as u64)
}

/// Owned multi-producer (`HSA_QUEUE_TYPE_MULTI`) HSA queue for Module #4B
/// autonomous GPU hardware-doorbell self-enqueue (`FERRITE_GPU_AQL_SELF_ENQUEUE=1`).
pub struct OwnedGpuAutonomousQueue {
    rt: Arc<HsaRuntime>,
    queue: *mut HsaQueue,
    done_signal: HsaSignal,
    endpoints: HsaGpuDoorbellEndpoints,
    faulted: Arc<AtomicBool>,
}

unsafe impl Send for OwnedGpuAutonomousQueue {}

impl OwnedGpuAutonomousQueue {
    /// Create a multi-producer queue, extract its `amd_queue_v2_t` / `amd_signal_t`
    /// hardware doorbell endpoints, and fail closed unless `validate_for_gpu_self_enqueue()` passes.
    pub fn new(
        rt: Arc<HsaRuntime>,
        agent: HsaAgent,
        capacity: u32,
        faulted: Arc<AtomicBool>,
    ) -> Result<Self, HalError> {
        if !capacity.is_power_of_two() || capacity < 64 {
            return Err(HalError::InvalidInput {
                op: "OwnedGpuAutonomousQueue::new",
                msg: format!("capacity {capacity} must be a power of two >= 64"),
            });
        }
        let mut queue: *mut HsaQueue = std::ptr::null_mut();
        let code = unsafe {
            (rt.f_queue_create)(
                agent,
                capacity,
                HSA_QUEUE_TYPE_MULTI,
                Some(queue_error_cb),
                std::ptr::null_mut(),
                0,
                0,
                &mut queue,
            )
        };
        rt.hsa("hsa_queue_create(MULTI)", code)?;

        let mut done_signal = HsaSignal::default();
        let code = unsafe { (rt.f_signal_create)(0, 0, std::ptr::null(), &mut done_signal) };
        if let Err(e) = rt.hsa("hsa_signal_create", code) {
            let _ = unsafe { (rt.f_queue_destroy)(queue) };
            return Err(e);
        }

        let endpoints = unsafe {
            let amd_q = queue.cast::<AmdQueueV2Prefix>();
            let amd_sig = (*queue).doorbell_signal.handle as *const AmdSignalPrefix;
            HsaGpuDoorbellEndpoints {
                ring_base_addr: (*queue).base_address as u64,
                ring_mask: (*queue).size.saturating_sub(1),
                write_dispatch_id_ptr: std::ptr::addr_of!((*amd_q).write_dispatch_id) as u64,
                hardware_doorbell_ptr: (*amd_sig).hardware_doorbell_ptr as u64,
                doorbell_kind: (*amd_sig).kind,
            }
        };
        if let Err(e) = endpoints.validate_for_gpu_self_enqueue() {
            let _ = unsafe { (rt.f_signal_destroy)(done_signal) };
            let _ = unsafe { (rt.f_queue_destroy)(queue) };
            return Err(e);
        }

        Ok(Self {
            rt,
            queue,
            done_signal,
            endpoints,
            faulted,
        })
    }

    pub fn endpoints(&self) -> HsaGpuDoorbellEndpoints {
        self.endpoints
    }

    pub fn done_signal(&self) -> HsaSignal {
        self.done_signal
    }

    pub fn load_write_index(&self) -> u64 {
        unsafe { (self.rt.f_queue_load_write_index_relaxed)(self.queue) }
    }

    pub fn load_read_index(&self) -> u64 {
        unsafe { (self.rt.f_queue_load_read_index_scacquire)(self.queue) }
    }

    /// Total packet slots in the ring (`ring_mask + 1`).
    pub fn capacity(&self) -> u32 {
        self.endpoints.ring_mask + 1
    }

    /// Submit one 1D seed kernel packet (e.g. Layer-0 autonomous router) and wait
    /// up to `timeout_ms` for the GPU-emitted final `BARRIER_AND(done_signal)` to complete.
    pub fn submit_seed_and_wait(
        &mut self,
        wg_x: u16,
        grid_x: u32,
        kernel_object: u64,
        kernarg_address: u64,
        timeout_ms: u64,
    ) -> Result<(), HalError> {
        self.submit_seed_and_wait_checked(wg_x, grid_x, kernel_object, kernarg_address, 1, timeout_ms)
    }

    /// Flow-controlled variant of [`Self::submit_seed_and_wait`]: before writing the
    /// seed packet, reserve `reserved_packets` ring slots (seed + every packet the
    /// GPU self-enqueues from it) and wait up to `timeout_ms` for the CP `read_idx`
    /// to advance far enough. After the completion signal fires, also wait for the
    /// CP `read_idx` to pass the seed packet so the ring is verifiably drained.
    pub fn submit_seed_and_wait_checked(
        &mut self,
        wg_x: u16,
        grid_x: u32,
        kernel_object: u64,
        kernarg_address: u64,
        reserved_packets: u64,
        timeout_ms: u64,
    ) -> Result<(), HalError> {
        if self.faulted.load(Ordering::Acquire) {
            return Err(HalError::Hip {
                op: "OwnedGpuAutonomousQueue::submit_seed_and_wait (faulted)",
                code: -1,
            });
        }
        let t0 = std::time::Instant::now();
        let limit = std::time::Duration::from_millis(timeout_ms);
        // Ring flow control: block until `reserved_packets` slots are free.
        loop {
            let write_idx = self.load_write_index();
            let read_idx = self.load_read_index();
            if validate_autonomous_ring_budget(self.capacity(), write_idx, read_idx, reserved_packets)? {
                break;
            }
            if t0.elapsed() > limit {
                let inflight = write_idx.wrapping_sub(read_idx);
                return Err(HalError::ArenaOom {
                    requested: reserved_packets as usize,
                    remaining: (self.capacity() as u64 - inflight) as usize,
                });
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        unsafe { (self.rt.f_signal_store_screlease)(self.done_signal, 0) };
        let idx = unsafe { (self.rt.f_queue_add_write_index_relaxed)(self.queue, 1) };
        let mask = self.endpoints.ring_mask as u64;
        let slot = idx & mask;
        let pkt = unsafe {
            (*self.queue)
                .base_address
                .cast::<u8>()
                .add((slot * 64) as usize)
                .cast::<HsaKernelDispatchPacket>()
        };
        const FULL_HDR_KERNEL_1D_SYS: u32 =
            (HSA_PACKET_TYPE_KERNEL_DISPATCH as u32)
                | (HSA_PACKET_HEADER_BARRIER as u32)
                | ((HSA_FENCE_SCOPE_SYSTEM as u32) << 9)
                | ((HSA_FENCE_SCOPE_SYSTEM as u32) << 11)
                | (1u32 << 16);
        unsafe {
            (*pkt).workgroup_size_x = wg_x;
            (*pkt).workgroup_size_y = 1;
            (*pkt).workgroup_size_z = 1;
            (*pkt).reserved0 = 0;
            (*pkt).grid_size_x = grid_x;
            (*pkt).grid_size_y = 1;
            (*pkt).grid_size_z = 1;
            (*pkt).private_segment_size = 0;
            (*pkt).group_segment_size = 0;
            (*pkt).kernel_object = kernel_object;
            (*pkt).kernarg_address = kernarg_address;
            (*pkt).reserved2 = 0;
            (*pkt).completion_signal = 0;
            std::sync::atomic::fence(Ordering::Release);
            (*pkt.cast::<AtomicU32>()).store(FULL_HDR_KERNEL_1D_SYS, Ordering::Release);
        }
        let doorbell = unsafe { (*self.queue).doorbell_signal };
        self.rt.signal_store_relaxed(doorbell, idx as i64);

        loop {
            let obs = self.rt.signal_wait_ne(self.done_signal, 0, 2_000_000);
            if obs != 0 {
                break;
            }
            if t0.elapsed() > limit {
                self.faulted.store(true, Ordering::Release);
                return Err(HalError::Hip {
                    op: "OwnedGpuAutonomousQueue::submit_seed_and_wait (timeout)",
                    code: -1,
                });
            }
        }
        // Drain verification: wait up to the remaining timeout for the CP read
        // pointer to catch up past the seed packet before returning.
        let drain_target = idx.wrapping_add(1);
        while self.load_read_index().wrapping_sub(drain_target) >= (1u64 << 63) {
            if t0.elapsed() > limit {
                self.faulted.store(true, Ordering::Release);
                return Err(HalError::Hip {
                    op: "OwnedGpuAutonomousQueue::submit_seed_and_wait (drain timeout)",
                    code: -1,
                });
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        Ok(())
    }
}

impl Drop for OwnedGpuAutonomousQueue {
    fn drop(&mut self) {
        if self.faulted.load(Ordering::Acquire) {
            return;
        }
        let _ = unsafe { (self.rt.f_signal_destroy)(self.done_signal) };
        let _ = unsafe { (self.rt.f_queue_destroy)(self.queue) };
    }
}

// ---------------------------------------------------------------------------
// AQL ring writer (HSA exact publish order).
// ---------------------------------------------------------------------------

/// Doorbell sink for [`AqlRingWriter`]. The real queue rings
/// `hsa_queue_add_write_index_relaxed`; CPU tests record the index in an
/// [`AtomicU64`] instead of touching the GPU.
pub trait Doorbell {
    fn ring(&self, write_index: u64) -> Result<(), HalError>;
}

/// [`Doorbell`] over a real HSA queue. Tracks the last index it rang and
/// adds the delta, because `hsa_queue_add_write_index_relaxed` advances the
/// queue's write index by an increment, not an absolute value.
pub struct HsaQueueDoorbell<'q, 'r> {
    queue: &'q HsaQueueHandle<'r>,
    last: AtomicU64,
}

impl<'q, 'r> HsaQueueDoorbell<'q, 'r> {
    /// Wrap a live queue handle as a doorbell sink.
    pub fn new(queue: &'q HsaQueueHandle<'r>) -> Self {
        Self {
            queue,
            last: AtomicU64::new(0),
        }
    }
}

impl Doorbell for HsaQueueDoorbell<'_, '_> {
    fn ring(&self, write_index: u64) -> Result<(), HalError> {
        let inc = write_index.wrapping_sub(self.last.load(Ordering::Relaxed));
        if inc > 0 {
            self.queue.add_write_index_relaxed(inc);
            self.last.store(write_index, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Lock-free AQL ring writer over a power-of-two `HsaKernelDispatchPacket`
/// ring buffer.
///
/// Publish order is HSA-exact: every packet field except the leading
/// `header|setup` word is written first (plain stores), then the first 4 bytes
/// — the union of `header` (u16) and `setup` (u16), i.e. `full_header` in
/// `hsa_kernel_dispatch_packet_s` — are stored with `Release` ordering, then
/// the doorbell rings. A consumer that observes the new header word is
/// guaranteed to see the whole packet body.
pub struct AqlRingWriter {
    ring: Vec<HsaKernelDispatchPacket>,
    capacity: usize,
    mask: usize,
    write_index: u64,
}

impl AqlRingWriter {
    /// Build a writer over `capacity` packets (`capacity` must be a power of
    /// two and at least 1, matching `hsa_queue_create`'s size contract).
    /// Allocates once here; [`AqlRingWriter::push`] never allocates.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two() && capacity > 0, "AQL ring capacity must be a power of two");
        let ring = vec![HsaKernelDispatchPacket::default(); capacity];
        Self {
            capacity,
            mask: capacity - 1,
            ring,
            write_index: 0,
        }
    }

    /// Total packets published so far (monotonic; equals the HSA queue write
    /// index the doorbell carries).
    pub fn write_index(&self) -> u64 {
        self.write_index
    }

    /// Capacity of the ring (power of two).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Read back a published slot by absolute index (0 = first packet ever
    /// published; wraps modulo capacity). Used by tests and by the consumer
    /// side of the ring.
    pub fn slot(&self, abs_index: u64) -> &HsaKernelDispatchPacket {
        &self.ring[(abs_index as usize) & self.mask]
    }

    /// Publish one packet: body fields first, `Release` store of the leading
    /// `header|setup` word, then the doorbell. Returns the absolute index of
    /// the published slot. Zero allocations after construction.
    pub fn push(
        &mut self,
        packet: &HsaKernelDispatchPacket,
        doorbell: &dyn Doorbell,
    ) -> Result<u64, HalError> {
        let abs = self.write_index;
        let slot = abs as usize & self.mask;
        let dst = self.ring[slot..].as_mut_ptr();
        unsafe {
            // 1. Body first: every field except the leading header word
            //    (bytes 0..2 = header, 2..4 = setup; together the C union's
            //    `full_header`).
            std::ptr::copy_nonoverlapping(
                (std::ptr::from_ref(packet) as *const u8).add(4),
                (dst as *mut u8).add(4),
                std::mem::size_of::<HsaKernelDispatchPacket>() - 4,
            );
            // 2. Release store of the 32-bit `header|setup` word publishes
            //    the body to any consumer that acquires the same word.
            //    AtomicU32 is layout-identical to the packet's leading
            //    u16 header + u16 setup pair (the C union's `full_header`).
            let header_setup = u32::from(packet.header) | (u32::from(packet.setup) << 16);
            let word = dst.cast::<AtomicU32>();
            (*word).store(header_setup, Ordering::Release);
        }
        self.write_index = abs + 1;
        // 3. Doorbell last: the dispatcher may only see the packet after the
        //    header word is published.
        doorbell.ring(self.write_index)?;
        Ok(abs)
    }
}

impl AqlTape {
    /// Replay every recorded packet into `writer`, zero allocations, one
    /// doorbell ring per packet. Returns the writer's final write index.
    pub fn replay_into(&self, writer: &mut AqlRingWriter, doorbell: &dyn Doorbell) -> Result<u64, HalError> {
        for packet in &self.packets {
            writer.push(packet, doorbell)?;
        }
        Ok(writer.write_index())
    }
}

// ---------------------------------------------------------------------------
// Concrete VRAM arena.
// ---------------------------------------------------------------------------

/// Concrete GPU arena: one `hipMalloc`'d [`VramBuffer`] carved by
/// [`VramArenaPlanner`]. Carve at startup, [`VramArena::freeze`] before
/// decode; steady state then does `0` allocations (AGENTS.md §2.3).
pub struct VramArena {
    buffer: VramBuffer,
    planner: VramArenaPlanner,
    faulted: bool,
}

impl VramArena {
    /// `hipMalloc` `capacity_bytes` and attach a planner over it.
    pub fn new(rt: &Arc<HipRuntime>, capacity_bytes: usize) -> Result<Self, HalError> {
        let buffer = VramBuffer::alloc(rt, capacity_bytes)?;
        Ok(Self {
            buffer,
            planner: VramArenaPlanner::new(capacity_bytes),
            faulted: false,
        })
    }

    /// Carve `bytes` aligned to `align` (planner enforces the 256 B minimum
    /// and rounds lengths up to 64 B).
    pub fn carve_bytes(&mut self, bytes: usize, align: usize) -> Result<VramSlice, HalError> {
        self.planner.carve_bytes(bytes, align)
    }

    /// Carve `count` `f32` elements (rounded to 16-float multiples).
    pub fn carve_f32(&mut self, count: usize) -> Result<VramSlice, HalError> {
        self.planner.carve_f32(count)
    }

    /// Device pointer of a carved slice: `base + slice.byte_offset`.
    pub fn slice_device_ptr(&self, slice: &VramSlice) -> u64 {
        (self.buffer.ptr() as u64) + slice.byte_offset as u64
    }

    /// Raw base device pointer of the arena.
    pub fn base_ptr(&self) -> u64 {
        self.buffer.ptr() as u64
    }

    /// Bytes used / remaining in the planner.
    pub fn used_bytes(&self) -> usize {
        self.planner.used_bytes()
    }

    pub fn remaining_bytes(&self) -> usize {
        self.planner.remaining_bytes()
    }

    /// Lock the steady state: later carves fail with
    /// [`HalError::SteadyStateAlloc`].
    pub fn freeze(&mut self) {
        self.planner.freeze();
    }

    pub fn is_frozen(&self) -> bool {
        self.planner.is_frozen()
    }

    /// Fail-stop: mark the arena faulted so its `VramBuffer` drop skips
    /// `hipFree` after a device fault (AGENTS.md §2.4).
    pub fn mark_faulted(&mut self) {
        self.faulted = true;
        self.buffer.mark_faulted();
    }

    pub fn faulted(&self) -> bool {
        self.faulted
    }
}

// ---------------------------------------------------------------------------
// CPU-only tests: no GPU, no real ROCm — fake .so + pure-Rust ring.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{c_char, CString};
    use std::process::Command;
    use std::sync::{Mutex, OnceLock};

    /// Serializes the fake-.so build/load (the file lives in the shared
    /// process temp dir, like the hip_ffi fake).
    static FAKE_HSA_LOCK: Mutex<()> = Mutex::new(());

    /// Doorbell that records the last index in an `AtomicU64` (CPU-only).
    #[derive(Default)]
    struct AtomicDoorbell(AtomicU64);

    impl Doorbell for AtomicDoorbell {
        fn ring(&self, write_index: u64) -> Result<(), HalError> {
            self.0.store(write_index, Ordering::Release);
            Ok(())
        }
    }

    fn pkt(kernel_object: u64, kernarg: u64, grid_x: u32) -> HsaKernelDispatchPacket {
        HsaKernelDispatchPacket::new_zero_spill(
            kernel_object,
            kernarg,
            [grid_x, 1, 1],
            [64, 1, 1],
            0,
            false,
            crate::aql::HSA_FENCE_SCOPE_AGENT,
            crate::aql::HSA_FENCE_SCOPE_AGENT,
        )
    }

    // -- ring writer: wrap-around + publish ordering ------------------------

    #[test]
    fn ring_writer_wraps_and_publishes_in_hsa_order() {
        let mut writer = AqlRingWriter::new(4);
        let doorbell = AtomicDoorbell::default();
        // 6 packets into a 4-slot ring: slots 0 and 1 wrap (packets 4, 5
        // overwrite 0, 1); slots 2 and 3 are written once and survive.
        for i in 0..6u64 {
            let abs = writer.push(&pkt(0x1000 + i, 0x7F00_0000_0000_0000 + i, 8), &doorbell)
                .unwrap();
            assert_eq!(abs, i, "absolute index must be monotonic");
        }
        assert_eq!(writer.write_index(), 6);
        assert_eq!(doorbell.0.load(Ordering::Acquire), 6, "doorbell carries the final write index");
        // Wrap-around: the last writer of a slot wins.
        assert_eq!(writer.slot(4).kernel_object, 0x1004, "packet 4 wrapped into ring slot 0");
        assert_eq!(writer.slot(5).kernel_object, 0x1005, "packet 5 wrapped into ring slot 1");
        assert_eq!(writer.slot(2).kernel_object, 0x1002, "single-write slots survive");
        assert_eq!(writer.slot(3).kernel_object, 0x1003, "single-write slots survive");
        // Publish order: the 32-bit `header|setup` word of a published slot
        // must equal the source packet's union word (plain body copy + one
        // Release store of bytes 0..4).
        let last = writer.slot(5);
        let expected_word = u32::from(last.header) | (u32::from(last.setup) << 16);
        assert_eq!(
            unsafe { *(last as *const HsaKernelDispatchPacket).cast::<u32>() },
            expected_word
        );
    }

    #[test]
    fn ring_writer_rejects_non_power_of_two_capacity() {
        // Panic contract: 0 and 3 are invalid ring sizes.
        let res = std::panic::catch_unwind(|| AqlRingWriter::new(0));
        assert!(res.is_err());
        let res = std::panic::catch_unwind(|| AqlRingWriter::new(3));
        assert!(res.is_err());
    }

    // -- tape replay ---------------------------------------------------------

    #[test]
    fn tape_replay_is_zero_alloc_with_exact_doorbell_index() {
        let mut tape = AqlTape::with_capacity(5);
        for i in 0..5u64 {
            tape.push(pkt(0xA000 + i, 0x7F00_1000_0000_0000 + i, 16));
        }
        let mut writer = AqlRingWriter::new(8);
        let doorbell = AtomicDoorbell::default();
        let final_index = tape.replay_into(&mut writer, &doorbell).unwrap();
        assert_eq!(final_index, 5, "replay publishes exactly N packets");
        assert_eq!(doorbell.0.load(Ordering::Acquire), 5, "exact doorbell index");
        for i in 0..5u64 {
            assert_eq!(writer.slot(i).kernel_object, 0xA000 + i);
            assert_eq!(writer.slot(i).grid_size_x, 16 * 64);
        }
        // Replaying into a fresh writer never touches the first writer's ring.
        let mut writer2 = AqlRingWriter::new(8);
        tape.replay_into(&mut writer2, &doorbell).unwrap();
        assert_eq!(writer2.slot(0).kernel_object, 0xA000);
    }

    // -- loader error reporting ----------------------------------------------

    #[test]
    fn hsa_runtime_missing_library_error_lists_candidates() {
        let err = HsaRuntime::load_from(&["libhsa-runtime64_definitely_missing.so"])
            .err()
            .expect("missing library must fail");
        match err {
            HalError::LibraryLoad { lib, msg } => {
                assert_eq!(lib, "libhsa-runtime64_definitely_missing.so");
                assert!(msg.contains("libhsa-runtime64_definitely_missing.so"), "{msg}");
            }
            other => panic!("expected LibraryLoad, got {other:?}"),
        }
    }

    // -- fake .so: init/queue/signal/doorbell through the real FFI ------------

    fn fake_hsa() -> Arc<HsaRuntime> {
        static RT: OnceLock<Arc<HsaRuntime>> = OnceLock::new();
        RT.get_or_init(|| {
            let dir = std::env::temp_dir();
            let src_path = dir.join("ferrite_hsa_aql_fake.c");
            let so_path = dir.join("ferrite_hsa_aql_fake.so");
            std::fs::write(&src_path, fake_source()).unwrap();
            let ok = Command::new("cc")
                .args(["-shared", "-fPIC", "-x", "c"])
                .arg(&src_path)
                .arg("-o")
                .arg(&so_path)
                .status()
                .expect("cc must exist for the fake-runtime tests");
            assert!(ok.success(), "cc failed to build the fake HSA shim");
            let owned = so_path.to_str().unwrap().to_owned();
            let path: &'static str = Box::leak(owned.into_boxed_str());
            Arc::new(HsaRuntime::load_from(&[path]).expect("fake HSA shim must load"))
        })
        .clone()
    }

    fn fake_source() -> String {
        r#"
#include <string.h>
#include <stdint.h>
long f_init_calls, f_shut_down_calls, f_queue_create_calls, f_queue_destroy_calls;
long f_signal_create_calls, f_signal_destroy_calls, f_doorbell_calls, f_read_index_loads;
long f_write_index_loads, f_store_write_index_calls, f_signal_store_relaxed_calls;
long f_doorbell_signal_stores;
long f_last_doorbell_inc, f_last_doorbell_val;
int f_gpu_count; /* number of agents reported by hsa_iterate_agents */
long f_reader_create_calls, f_reader_destroy_calls, f_exec_create_calls, f_exec_load_calls;
long f_exec_freeze_calls, f_exec_destroy_calls, f_sym_get_calls, f_sym_info_calls;
long f_pool_iterate_calls, f_pool_info_calls, f_pool_alloc_calls, f_pool_free_calls;
long f_allow_access_calls;
typedef struct { uint64_t handle; } agent_t;
typedef struct { uint64_t handle; } signal_t;
typedef struct { uint64_t handle; } reader_t;
typedef struct { uint64_t handle; } exec_t;
typedef struct { uint64_t handle; } loaded_t;
typedef struct { uint64_t handle; } sym_t;
typedef struct { uint64_t handle; } pool_t;
typedef struct { uint32_t* mem_flush; uint32_t* reg_flush; } hdp_flush_t;
/* Exact ROCm 10.1 hsa_queue_t layout (HSA_LARGE_MODEL on x86-64): the fake
   must match the Rust repr(C) field-for-field or offset_of! pins disagree. */
typedef struct { uint32_t type; uint32_t features; void* base_address;
                 uint64_t doorbell_signal; uint32_t size; uint32_t reserved1;
                 uint64_t id; } queue_t;
static queue_t g_queue;
static signal_t g_signal;
static reader_t g_reader;
static exec_t g_exec;
static loaded_t g_loaded;
static sym_t g_sym;
static pool_t g_pool;
static uint32_t g_hdp_mem_reg = 0;
static uint32_t g_hdp_reg_reg = 0;
/* 64-byte aligned: hsa_kernel_dispatch_packet_t is repr(C, align(64)) and
   debug builds check the alignment on every packet-slot dereference. */
_Alignas(64) static char g_ring[4096 * 64];
static uint64_t g_write_index, g_read_index;

uint32_t hsa_init(void) { f_init_calls++; return 0; }
uint32_t hsa_shut_down(void) { f_shut_down_calls++; return 0; }
static void put(char* dst, const char* s) {
    int i = 0;
    while (s[i]) { dst[i] = s[i]; i++; }
    dst[i] = 0;
}
uint32_t hsa_agent_get_info(agent_t a, uint32_t attr, void* out) {
    /* agent handle 1 = gfx1201 GPU, handle 2 = CPU decoy */
    if (attr == 17) { *(uint32_t*)out = (a.handle == 1) ? 1 : 0; return 0; }
    if (attr == 0) {
        put((char*)out, a.handle == 1 ? "gfx1201:sramecc+:xnack-" : "cpu-decoy");
        return 0;
    }
    if (attr == 0xA00E) {
        hdp_flush_t* h = (hdp_flush_t*)out;
        if (a.handle == 1) {
            h->mem_flush = &g_hdp_mem_reg;
            h->reg_flush = &g_hdp_reg_reg;
        } else {
            h->mem_flush = 0;
            h->reg_flush = 0;
        }
        return 0;
    }
    return 0;
}
typedef uint32_t (*cb_t)(agent_t, void*);
uint32_t hsa_iterate_agents(cb_t cb, void* data) {
    agent_t a; a.handle = 1; cb(a, data);
    a.handle = 2; cb(a, data);
    return 0;
}
uint32_t hsa_queue_create(agent_t a, uint32_t size, uint32_t type,
                          void (*cb)(uint32_t, queue_t*, void*), void* data,
                          uint32_t priv, uint32_t group, queue_t** out) {
    f_queue_create_calls++;
    g_queue.type = type; g_queue.features = 0; g_queue.base_address = g_ring;
    g_queue.doorbell_signal = 0x9999; g_queue.size = size;
    g_queue.reserved1 = 0; g_queue.id = 1;
    g_write_index = 0; g_read_index = 0;
    *out = &g_queue; return 0;
}
uint32_t hsa_queue_destroy(queue_t* q) { f_queue_destroy_calls++; return 0; }
uint64_t hsa_queue_add_write_index_relaxed(const queue_t* q, uint64_t inc) {
    f_doorbell_calls++; f_last_doorbell_inc = (long)inc;
    uint64_t prev = g_write_index;
    g_write_index += inc;
    /* Fake consumes instantly: the read index follows the write index so
       wait_drained() confirms without a real dispatcher thread. */
    g_read_index = g_write_index;
    return prev; /* hsa.h: "@return Previous value of the write index" */
}
void hsa_queue_store_write_index_screlease(const queue_t* q, uint64_t value) {
    (void)q;
    f_store_write_index_calls++;
    g_write_index = value;
}
uint64_t hsa_queue_load_read_index_scacquire(const queue_t* q) {
    f_read_index_loads++; return g_read_index;
}
uint64_t hsa_queue_load_write_index_relaxed(const queue_t* q) {
    f_write_index_loads++; return g_write_index;
}
uint32_t hsa_signal_create(int64_t initial, uint32_t n, const agent_t* c, signal_t* out) {
    f_signal_create_calls++; g_signal.handle = 7; *out = g_signal; return 0;
}
uint32_t hsa_signal_destroy(signal_t s) { f_signal_destroy_calls++; return 0; }
void hsa_signal_store_relaxed(signal_t s, int64_t v) {
    f_signal_store_relaxed_calls++;
    if (s.handle == g_queue.doorbell_signal) {
        f_doorbell_signal_stores++;
        f_last_doorbell_val = (long)v;
        g_read_index = (uint64_t)(v + 1);
    }
}
void hsa_signal_store_screlease(signal_t s, int64_t v) { (void)s; (void)v; }
int64_t hsa_signal_wait_scacquire(signal_t s, uint32_t cond, int64_t cmp,
                                  uint64_t timeout, uint32_t hint) {
    /* Fake completion semantics: waiting for != 0 reports completion (1);
       waiting for any other value reports that value (existing tests). */
    return (cmp == 0) ? 1 : cmp;
}
uint32_t hsa_code_object_reader_create_from_memory(const void* buf, size_t n, reader_t* out) {
    f_reader_create_calls++; g_reader.handle = 0x1111; *out = g_reader; return 0;
}
uint32_t hsa_code_object_reader_destroy(reader_t r) { f_reader_destroy_calls++; return 0; }
uint32_t hsa_executable_create_alt(uint32_t profile, uint32_t rounding,
                                   const char* opts, exec_t* out) {
    f_exec_create_calls++; g_exec.handle = 0x2222; *out = g_exec; return 0;
}
uint32_t hsa_executable_load_agent_code_object(exec_t e, agent_t a, reader_t r,
                                               const char* opts, loaded_t* out) {
    f_exec_load_calls++; g_loaded.handle = 0x3333; *out = g_loaded; return 0;
}
uint32_t hsa_executable_freeze(exec_t e, const char* opts) { f_exec_freeze_calls++; return 0; }
uint32_t hsa_executable_destroy(exec_t e) { f_exec_destroy_calls++; return 0; }
uint32_t hsa_executable_get_symbol_by_name(exec_t e, const char* name,
                                           const agent_t* a, sym_t* out) {
    f_sym_get_calls++;
    /* ROCm 10.1 AMD HSACO convention: kernel symbols carry the .kd suffix. */
    if (!strcmp(name, "ferrite_step_advance_v1.kd")) { g_sym.handle = 0x4444; *out = g_sym; return 0; }
    return 0x100; /* HSA_STATUS_ERROR_INVALID_SYMBOL_NAME */
}
uint32_t hsa_executable_symbol_get_info(sym_t s, uint32_t attr, void* value) {
    f_sym_info_calls++;
    switch (attr) {
    case 0:  *(uint32_t*)value = 1; return 0;             /* TYPE = KERNEL */
    case 11: *(uint32_t*)value = 48; return 0;            /* KERNARG_SEGMENT_SIZE */
    case 13: *(uint32_t*)value = 0; return 0;             /* GROUP_SEGMENT_SIZE */
    case 14: *(uint32_t*)value = 0; return 0;             /* PRIVATE_SEGMENT_SIZE */
    case 22: *(uint64_t*)value = 0xDEADBEEFULL; return 0; /* KERNEL_OBJECT */
    }
    return 0x100;
}
typedef uint32_t (*pool_cb_t)(pool_t, void*);
uint32_t hsa_amd_agent_iterate_memory_pools(agent_t a, pool_cb_t cb, void* data) {
    f_pool_iterate_calls++;
    g_pool.handle = (a.handle == 1) ? 0x5555 : 0x6666;
    cb(g_pool, data);
    return 0;
}
uint32_t hsa_amd_memory_pool_get_info(pool_t p, uint32_t attr, void* value) {
    f_pool_info_calls++;
    switch (attr) {
    case 0:  *(uint32_t*)value = 0; return 0;   /* SEGMENT = GLOBAL */
    case 1:  *(uint32_t*)value = 3; return 0;   /* FLAGS = KERNARG_INIT|FINE_GRAINED */
    case 5:  *(uint8_t*)value = 1; return 0;    /* RUNTIME_ALLOC_ALLOWED */
    case 7:  *(size_t*)value = 64; return 0;    /* RUNTIME_ALLOC_ALIGNMENT */
    case 15: *(uint8_t*)value = 1; return 0;    /* ACCESSIBLE_BY_ALL */
    case 17: *(uint32_t*)value = (p.handle == 0x5555) ? 1 : 0; return 0; /* LOCATION */
    }
    return 0x100;
}
uint32_t hsa_amd_memory_pool_allocate(pool_t p, size_t size, uint32_t flags, void** ptr) {
    /* 64-byte aligned: hsa_kernel_dispatch_packet_t is repr(C, align(64)) and
       debug builds check the alignment on every packet-slot dereference. */
    (void)p; (void)size; (void)flags;
    f_pool_alloc_calls++; static _Alignas(64) char blk[65536]; *ptr = blk; return 0;
}
uint32_t hsa_amd_memory_pool_free(void* ptr) { f_pool_free_calls++; return 0; }
uint32_t hsa_amd_agents_allow_access(uint32_t n, const agent_t* agents,
                                     const uint32_t* flags, const void* ptr) {
    f_allow_access_calls++; return 0;
}
void fake_reset(void) {
    f_init_calls = f_shut_down_calls = f_queue_create_calls = f_queue_destroy_calls = 0;
    f_signal_create_calls = f_signal_destroy_calls = f_doorbell_calls = f_read_index_loads = 0;
    f_write_index_loads = f_store_write_index_calls = f_signal_store_relaxed_calls = 0;
    f_doorbell_signal_stores = 0;
    f_reader_create_calls = f_reader_destroy_calls = f_exec_create_calls = f_exec_load_calls = 0;
    f_exec_freeze_calls = f_exec_destroy_calls = f_sym_get_calls = f_sym_info_calls = 0;
    f_pool_iterate_calls = f_pool_info_calls = f_pool_alloc_calls = f_pool_free_calls = 0;
    f_allow_access_calls = 0;
    f_last_doorbell_inc = -1;
    f_last_doorbell_val = -1;
    g_hdp_mem_reg = 0;
    g_hdp_reg_reg = 0;
}
long fake_get(const char* name) {
    if (!strcmp(name, "init")) return f_init_calls;
    if (!strcmp(name, "shut_down")) return f_shut_down_calls;
    if (!strcmp(name, "queue_create")) return f_queue_create_calls;
    if (!strcmp(name, "queue_destroy")) return f_queue_destroy_calls;
    if (!strcmp(name, "signal_create")) return f_signal_create_calls;
    if (!strcmp(name, "signal_destroy")) return f_signal_destroy_calls;
    if (!strcmp(name, "doorbell")) return f_doorbell_calls;
    if (!strcmp(name, "read_index_loads")) return f_read_index_loads;
    if (!strcmp(name, "write_index_loads")) return f_write_index_loads;
    if (!strcmp(name, "store_write_index")) return f_store_write_index_calls;
    if (!strcmp(name, "signal_store_relaxed")) return f_signal_store_relaxed_calls;
    if (!strcmp(name, "doorbell_signal_stores")) return f_doorbell_signal_stores;
    if (!strcmp(name, "last_doorbell_inc")) return f_last_doorbell_inc;
    if (!strcmp(name, "last_doorbell_val")) return f_last_doorbell_val;
    if (!strcmp(name, "hdp_mem_reg")) return (long)g_hdp_mem_reg;
    if (!strcmp(name, "reader_create")) return f_reader_create_calls;
    if (!strcmp(name, "reader_destroy")) return f_reader_destroy_calls;
    if (!strcmp(name, "exec_create")) return f_exec_create_calls;
    if (!strcmp(name, "exec_load")) return f_exec_load_calls;
    if (!strcmp(name, "exec_freeze")) return f_exec_freeze_calls;
    if (!strcmp(name, "exec_destroy")) return f_exec_destroy_calls;
    if (!strcmp(name, "sym_get")) return f_sym_get_calls;
    if (!strcmp(name, "sym_info")) return f_sym_info_calls;
    if (!strcmp(name, "pool_iterate")) return f_pool_iterate_calls;
    if (!strcmp(name, "pool_info")) return f_pool_info_calls;
    if (!strcmp(name, "pool_alloc")) return f_pool_alloc_calls;
    if (!strcmp(name, "pool_free")) return f_pool_free_calls;
    if (!strcmp(name, "allow_access")) return f_allow_access_calls;
    return -999;
}
"#
        .to_string()
    }

    fn fake_get(rt: &HsaRuntime, name: &str) -> i64 {
        unsafe {
            let f: Symbol<unsafe extern "C" fn(*const c_char) -> i64> =
                rt.library().get(b"fake_get").unwrap();
            f(CString::new(name).unwrap().as_ptr())
        }
    }

    fn fake_reset(rt: &HsaRuntime) {
        unsafe {
            let f: Symbol<unsafe extern "C" fn()> = rt.library().get(b"fake_reset").unwrap();
            f();
        }
    }

    #[test]
    fn fake_hsa_runtime_exposes_queue_and_signal_lifecycle() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);

        // GPU agent selection: handle 1 is the GPU, handle 2 the CPU decoy.
        let gpus = rt.gpu_agents().unwrap();
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].handle, 1);
        assert!(rt.agent_is_gpu(gpus[0]).unwrap());

        {
            let queue = rt.queue_create(gpus[0], 16).unwrap();
            let signal = rt.signal_create(0).unwrap();
            assert_eq!(fake_get(&rt, "queue_create"), 1);
            assert_eq!(fake_get(&rt, "signal_create"), 1);

            // Doorbell through the real FFI: HsaQueueDoorbell rings the
            // queue with per-call increments; the fake returns the PREVIOUS
            // write index (hsa.h "@return Previous value").
            let doorbell = HsaQueueDoorbell::new(&queue);
            doorbell.ring(1).unwrap();
            doorbell.ring(2).unwrap(); // second call rings inc = 1
            assert_eq!(fake_get(&rt, "doorbell"), 2);
            assert_eq!(fake_get(&rt, "last_doorbell_inc"), 1);
            assert_eq!(queue.add_write_index_relaxed(1), 2, "add returns the PREVIOUS write index; queue moves 2 -> 3");
            assert_eq!(queue.base_write_index(), 3, "write index after the direct ring");
            assert_eq!(queue.load_read_index_scacquire(), 3, "the fake queue consumes instantly (read index follows write)");

            // Signal wait returns the compare value (fake semantics).
            assert_eq!(signal.wait_ne(3, u64::MAX), 3);
            signal.store_screlease(1);
        }
        // RAII: drops destroy the queue and the signal.
        assert_eq!(fake_get(&rt, "queue_destroy"), 1);
        assert_eq!(fake_get(&rt, "signal_destroy"), 1);
        rt.shut_down().unwrap();
        assert_eq!(fake_get(&rt, "shut_down"), 1);
    }

    #[test]
    fn fake_hsa_fail_stop_skips_release_after_fault() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        fake_reset(&rt);
        let gpus = rt.gpu_agents().unwrap();
        {
            let mut queue = rt.queue_create(gpus[0], 16).unwrap();
            let mut signal = rt.signal_create(0).unwrap();
            queue.mark_faulted();
            signal.mark_faulted();
            assert!(queue.faulted() && signal.faulted());
        }
        assert_eq!(fake_get(&rt, "queue_destroy"), 0, "faulted queue must skip destroy");
        assert_eq!(fake_get(&rt, "signal_destroy"), 0, "faulted signal must skip destroy");
    }

    // -- Wave 14 Slice A: agent name selection, executable, slab, dispatcher --

    #[test]
    fn fake_select_gfx1201_agent_matches_by_name_not_index() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);
        // The fake reports two agents: handle 1 = "gfx1201:sramecc+:xnack-"
        // (GPU), handle 2 = "cpu-decoy". Selection must match the NAME.
        let agent = rt.select_gfx1201_agent().unwrap();
        assert_eq!(agent.handle, 1, "only the gfx1201-named GPU agent may be selected");
        assert!(rt.agent_name(agent).unwrap().starts_with("gfx1201"));
        let names: Vec<String> = rt
            .all_agents()
            .unwrap()
            .into_iter()
            .map(|a| rt.agent_name(a).unwrap())
            .collect();
        assert_eq!(names.len(), 2);
        assert!(names.iter().any(|n| n.starts_with("gfx1201")));
        rt.shut_down().unwrap();
    }

    #[test]
    fn fake_executable_resolves_kd_symbol_and_slab_frees() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);
        let agent = rt.select_gfx1201_agent().unwrap();

        // Kernarg pool: the fake exposes one GLOBAL/KERNARG_INIT/FINE_GRAINED
        // pool with 64 B alignment that is accessible by all.
        let (pool, align) = rt.select_kernarg_pool(agent).unwrap();
        assert_eq!(pool.handle, 0x5555);
        assert_eq!(align, 64);
        assert!(rt.pool_accessible_by_all(pool).unwrap());

        {
            let exe = HsaExecutableHandle::load(&rt, agent, b"fake hsaco bytes").unwrap();
            assert_eq!(fake_get(&rt, "reader_create"), 1);
            assert_eq!(fake_get(&rt, "exec_create"), 1);
            assert_eq!(fake_get(&rt, "exec_load"), 1);
            assert_eq!(fake_get(&rt, "exec_freeze"), 1);
            // The fake resolves ONLY "ferrite_step_advance_v1.kd": the .kd-first
            // probe must succeed on its first candidate (exactly 1 lookup).
            let desc = exe.resolve_kernel("ferrite_step_advance_v1").unwrap();
            assert_eq!(fake_get(&rt, "sym_get"), 1, ".kd suffix must resolve on the first try");
            assert_eq!(desc.kernel_object, 0xDEAD_BEEF);
            assert_eq!(desc.kernarg_size, 48);
            assert_eq!(desc.group_segment_size, 0);
            assert_eq!(desc.private_segment_size, 0);
        }
        assert_eq!(fake_get(&rt, "exec_destroy"), 1);
        assert_eq!(fake_get(&rt, "reader_destroy"), 1);

        {
            let slab = HsaMemorySlab::new(&rt, pool, align, 100).unwrap();
            assert_eq!(slab.size(), 128, "100 B must round up to the 64 B pool alignment");
            assert!(!slab.ptr().is_null());
            assert!(unsafe { slab.as_slice() }.iter().all(|b| *b == 0), "slab must be zero-filled");
        }
        assert_eq!(fake_get(&rt, "pool_free"), 1);
        rt.shut_down().unwrap();
    }

    #[test]
    fn fake_dispatcher_submit_batch_publishes_hsa_order_one_doorbell() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);
        let agent = rt.select_gfx1201_agent().unwrap();
        let mut disp = HsaLiveAqlDispatcher::new(&rt, agent, 16, 256).unwrap();
        assert_eq!(fake_get(&rt, "pool_alloc"), 1);
        // ACCESSIBLE_BY_ALL is true in the fake -> no allow_access call.
        assert_eq!(fake_get(&rt, "allow_access"), 0);

        let done = disp.done_signal().handle();
        let base = disp.queue().base_write_index();
        assert_eq!(base, 0);
        let packets: Vec<HsaKernelDispatchPacket> = (0..3)
            .map(|i| pkt(0x1000 + i, 0x7F00_0000_0000_0000 + i, 1))
            .collect();
        disp.submit_batch(&packets, done, u64::MAX).unwrap();

        // ONE doorbell for the whole batch, increment = packet count.
        assert_eq!(fake_get(&rt, "doorbell"), 1);
        assert_eq!(fake_get(&rt, "last_doorbell_inc"), 3);
        assert_eq!(disp.queue().base_write_index(), 3);

        // Publish order + completion-signal placement, read back from the ring.
        for i in 0..3u64 {
            let slot = unsafe { &*disp.queue().packet_slot(base, i) };
            assert_eq!(slot.kernel_object, 0x1000 + i);
            let expected_word = u32::from(slot.header) | (u32::from(slot.setup) << 16);
            assert_eq!(
                unsafe { *(slot as *const HsaKernelDispatchPacket).cast::<u32>() },
                expected_word
            );
            if i < 2 {
                assert_eq!(slot.completion_signal, 0, "only the final packet carries the signal");
            } else {
                assert_eq!(slot.completion_signal, 7, "final packet carries the fake signal handle");
            }
        }
        assert!(!disp.faulted());
        drop(disp);
        assert_eq!(fake_get(&rt, "queue_destroy"), 1);
        assert_eq!(fake_get(&rt, "signal_destroy"), 1);
        assert_eq!(fake_get(&rt, "pool_free"), 1);
        rt.shut_down().unwrap();
    }

    // -- VramArena pointer arithmetic ----------------------------------------

    #[test]
    fn vram_arena_slice_ptr_is_base_plus_offset_and_freeze_locks() {
        use crate::hip_ffi::tests::{fake_get, fake_reset, fake_runtime, FAKE_SO_LOCK};
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        let mut arena = VramArena::new(&rt, 4096).unwrap();
        let base = arena.base_ptr();
        assert_ne!(base, 0, "fake hipMalloc must return a real device pointer");
        assert_eq!(fake_get(&rt, "malloc"), 1);

        // carve_f32(17): 32 floats * 4 B = 128 B at offset 0 (arena.rs rules).
        let s0 = arena.carve_f32(17).unwrap();
        assert_eq!(s0.byte_offset, 0);
        assert_eq!(s0.byte_len, 128);
        assert_eq!(arena.slice_device_ptr(&s0), base + s0.byte_offset as u64);

        // Next carve starts at the 256 B MALL alignment: offset 256.
        let s1 = arena.carve_bytes(512, 256).unwrap();
        assert_eq!(s1.byte_offset, 256);
        assert_eq!(arena.slice_device_ptr(&s1), base + 256);
        assert_eq!(arena.used_bytes(), 256 + 512);

        // Freeze locks the steady state; later carves fail.
        arena.freeze();
        assert!(arena.is_frozen());
        assert!(matches!(
            arena.carve_f32(4),
            Err(HalError::SteadyStateAlloc { .. })
        ));

        // Fail-stop: a faulted arena skips hipFree on drop.
        let mut arena2 = VramArena::new(&rt, 4096).unwrap();
        let free_before = fake_get(&rt, "free");
        arena2.mark_faulted();
        assert!(arena2.faulted());
        drop(arena2);
        assert_eq!(fake_get(&rt, "free"), free_before, "faulted arena must skip hipFree");
    }

    // -- Owned PassTape + Dispatcher + HDP + host-fine pool -----------------

    fn sample_meta(sym: &str, kernarg_size: u32, group_size: u32, private_size: u32) -> HsaKernelMeta {
        use crate::aql_code::{HiddenArg, KernelArgLayout};
        HsaKernelMeta {
            symbol: sym.to_owned(),
            kernarg_size,
            group_size,
            private_size,
            dynamic_stack: false,
            args: vec![
                KernelArgLayout { offset: 0, size: 8, hidden: HiddenArg::None },
                KernelArgLayout { offset: 8, size: 4, hidden: HiddenArg::None },
                KernelArgLayout { offset: 12, size: 4, hidden: HiddenArg::BlockCountX },
                KernelArgLayout { offset: 16, size: 2, hidden: HiddenArg::GroupSizeX },
                KernelArgLayout { offset: 18, size: 2, hidden: HiddenArg::GridDims },
                KernelArgLayout { offset: 20, size: 4, hidden: HiddenArg::DynamicLds },
            ],
        }
    }

    #[test]
    fn owned_pass_tape_scopes_barrier_and_hdp_flush() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);

        let gpu = rt.select_gfx1201_agent().unwrap();
        let cpus = rt.cpu_agents().unwrap();
        assert_eq!(cpus.len(), 1);
        assert_eq!(cpus[0].handle, 2);

        let (host_pool, host_align) = rt.select_host_fine_pool().unwrap();
        assert_eq!(host_pool.handle, 0x6666);
        assert_eq!(host_align, 64);

        let hdp = rt.agent_hdp_flush(gpu).unwrap();
        assert!(!hdp.is_null(), "fake GPU agent must expose HDP flush register");

        let faulted = Arc::new(AtomicBool::new(false));
        let (pool, align) = rt.select_kernarg_pool(gpu).unwrap();
        let m0 = sample_meta("k0.kd", 24, 128, 0);
        let m1 = sample_meta("k1.kd", 32, 256, 16);
        let m2 = sample_meta("k2.kd", 24, 0, 8);

        let steps = [
            AqlCompiledStep {
                kernel_object: 0x1111,
                meta: &m0,
                explicit_args: vec![1u64.to_le_bytes().to_vec(), 10u32.to_le_bytes().to_vec()],
                grid: [4, 1, 1],
                block: [64, 1, 1],
                dynamic_lds: 512,
                barrier: true,
            },
            AqlCompiledStep {
                kernel_object: 0x2222,
                meta: &m1,
                explicit_args: vec![2u64.to_le_bytes().to_vec(), 20u32.to_le_bytes().to_vec()],
                grid: [8, 1, 1],
                block: [128, 1, 1],
                dynamic_lds: 0,
                barrier: false,
            },
            AqlCompiledStep {
                kernel_object: 0x3333,
                meta: &m2,
                explicit_args: vec![3u64.to_le_bytes().to_vec(), 30u32.to_le_bytes().to_vec()],
                grid: [2, 1, 1],
                block: [32, 1, 1],
                dynamic_lds: 64,
                barrier: true,
            },
        ];

        let tape = OwnedAqlPassTape::compile(
            rt.clone(),
            gpu,
            pool,
            align,
            hdp,
            &steps,
            faulted.clone(),
        )
        .unwrap();

        assert_eq!(fake_get(&rt, "hdp_mem_reg"), 1, "HDP flush register must be written");
        assert_eq!(tape.len(), 3);
        assert_eq!(tape.step_names(), &["k0", "k1", "k2"]);
        let pkts = tape.packets();

        // Packet 0: acq=SYSTEM (2), rel=AGENT (1), barrier=true (bit 8 set).
        assert_eq!((pkts[0].header >> 9) & 0x3, HSA_FENCE_SCOPE_SYSTEM);
        assert_eq!((pkts[0].header >> 11) & 0x3, HSA_FENCE_SCOPE_AGENT);
        assert_ne!(pkts[0].header & HSA_PACKET_HEADER_BARRIER, 0);
        assert_eq!(pkts[0].group_segment_size, 128 + 512);
        assert_eq!(pkts[0].private_segment_size, 0);

        // Packet 1: acq=AGENT (1), rel=AGENT (1), barrier=false (bit 8 cleared!).
        assert_eq!((pkts[1].header >> 9) & 0x3, HSA_FENCE_SCOPE_AGENT);
        assert_eq!((pkts[1].header >> 11) & 0x3, HSA_FENCE_SCOPE_AGENT);
        assert_eq!(pkts[1].header & HSA_PACKET_HEADER_BARRIER, 0);
        assert_eq!(pkts[1].group_segment_size, 256);
        assert_eq!(pkts[1].private_segment_size, 16);

        // Packet 2 (N-1): acq=AGENT (1), rel=SYSTEM (2), barrier=true (bit 8 set).
        assert_eq!((pkts[2].header >> 9) & 0x3, HSA_FENCE_SCOPE_AGENT);
        assert_eq!((pkts[2].header >> 11) & 0x3, HSA_FENCE_SCOPE_SYSTEM);
        assert_ne!(pkts[2].header & HSA_PACKET_HEADER_BARRIER, 0);
        assert_eq!(pkts[2].group_segment_size, 64);
        assert_eq!(pkts[2].private_segment_size, 8);

        // 64B-aligned kernarg slots.
        assert_eq!(pkts[0].kernarg_address % 64, 0);
        assert_eq!(pkts[1].kernarg_address - pkts[0].kernarg_address, 64);
        assert_eq!(pkts[2].kernarg_address - pkts[1].kernarg_address, 64);

        // Single-packet tape has BOTH acq=SYSTEM and rel=SYSTEM.
        let single_tape = OwnedAqlPassTape::compile(
            rt.clone(),
            gpu,
            pool,
            align,
            std::ptr::null_mut(),
            &steps[..1],
            faulted.clone(),
        )
        .unwrap();
        let sp = &single_tape.packets()[0];
        assert_eq!((sp.header >> 9) & 0x3, HSA_FENCE_SCOPE_SYSTEM);
        assert_eq!((sp.header >> 11) & 0x3, HSA_FENCE_SCOPE_SYSTEM);

        // Submit through OwnedAqlTapeDispatcher (capacity 4096).
        let exe = OwnedHsaExecutable::load(rt.clone(), gpu, b"fake hsaco", faulted.clone()).unwrap();
        assert_eq!(exe.handle(), 0x2222);
        let desc = exe.resolve_kernel("ferrite_step_advance_v1").unwrap();
        assert_eq!(desc.kernel_object, 0xDEAD_BEEF);

        let mut disp = OwnedAqlTapeDispatcher::new(rt.clone(), gpu, faulted.clone()).unwrap();
        assert_eq!(disp.queue_capacity(), OWNED_AQL_QUEUE_CAPACITY);

        disp.submit_pass_tape(&tape, 5_000_000_000).unwrap();
        assert_eq!(fake_get(&rt, "store_write_index"), 1);
        assert_eq!(fake_get(&rt, "doorbell_signal_stores"), 1);
        assert_eq!(fake_get(&rt, "last_doorbell_val"), 2); // base(0) + n(3) - 1 = 2
        assert_eq!(disp.write_index(), 3);

        disp.submit_pass_tape(&single_tape, 5_000_000_000).unwrap();
        assert_eq!(fake_get(&rt, "store_write_index"), 2);
        assert_eq!(fake_get(&rt, "last_doorbell_val"), 3); // base(3) + n(1) - 1 = 3
        assert_eq!(disp.write_index(), 4);

        // Chained zero-acquire + no-intermediate-release mode.
        let chained_tape = OwnedAqlPassTape::compile_with_fence_mode(
            rt.clone(),
            gpu,
            pool,
            align,
            hdp,
            &steps,
            faulted.clone(),
            true,
            true,
        )
        .unwrap();
        let cpkts = chained_tape.packets();
        assert_eq!((cpkts[0].header >> 9) & 0x3, HSA_FENCE_SCOPE_SYSTEM);
        assert_eq!((cpkts[0].header >> 11) & 0x3, HSA_FENCE_SCOPE_NONE);
        assert_eq!((cpkts[1].header >> 9) & 0x3, HSA_FENCE_SCOPE_NONE);
        assert_eq!((cpkts[1].header >> 11) & 0x3, HSA_FENCE_SCOPE_NONE);
        assert_eq!((cpkts[2].header >> 9) & 0x3, HSA_FENCE_SCOPE_NONE);
        assert_eq!((cpkts[2].header >> 11) & 0x3, HSA_FENCE_SCOPE_SYSTEM);

        // Async submit + explicit wait advances write index and clears inflight.
        assert!(!disp.has_inflight());
        disp.submit_pass_tape_async(&chained_tape, 5_000_000_000).unwrap();
        assert!(disp.has_inflight());
        assert_eq!(disp.write_index(), 7);
        disp.wait_inflight_tape(5_000_000_000).unwrap();
        assert!(!disp.has_inflight());

        drop(disp);
        drop(single_tape);
        drop(tape);
        drop(exe);
        assert_eq!(fake_get(&rt, "queue_destroy"), 1);
        assert_eq!(fake_get(&rt, "signal_destroy"), 1);
        assert_eq!(fake_get(&rt, "pool_free"), 2);
        assert_eq!(fake_get(&rt, "exec_destroy"), 1);
        rt.shut_down().unwrap();
    }

    #[test]
    fn owned_types_skip_teardown_when_faulted() {
        let _guard = FAKE_HSA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_hsa();
        rt.init().unwrap();
        fake_reset(&rt);

        let gpu = rt.select_gfx1201_agent().unwrap();
        let (pool, align) = rt.select_kernarg_pool(gpu).unwrap();
        let faulted = Arc::new(AtomicBool::new(false));
        let exe = OwnedHsaExecutable::load(rt.clone(), gpu, b"fake hsaco", faulted.clone()).unwrap();
        let meta = sample_meta("k0.kd", 24, 0, 0);
        let step = AqlCompiledStep {
            kernel_object: 0x1111,
            meta: &meta,
            explicit_args: vec![1u64.to_le_bytes().to_vec(), 2u32.to_le_bytes().to_vec()],
            grid: [1, 1, 1],
            block: [64, 1, 1],
            dynamic_lds: 0,
            barrier: false,
        };
        let tape = OwnedAqlPassTape::compile(
            rt.clone(),
            gpu,
            pool,
            align,
            std::ptr::null_mut(),
            &[step],
            faulted.clone(),
        )
        .unwrap();
        let disp = OwnedAqlTapeDispatcher::new(rt.clone(), gpu, faulted.clone()).unwrap();

        disp.mark_faulted();
        assert!(exe.is_faulted());
        assert!(disp.is_faulted());

        drop(disp);
        drop(tape);
        drop(exe);

        assert_eq!(fake_get(&rt, "queue_destroy"), 0, "faulted dispatcher must skip queue_destroy");
        assert_eq!(fake_get(&rt, "signal_destroy"), 0, "faulted dispatcher must skip signal_destroy");
        assert_eq!(fake_get(&rt, "pool_free"), 0, "faulted tape must skip pool_free");
        assert_eq!(fake_get(&rt, "exec_destroy"), 0, "faulted exe must skip exec_destroy");
        assert_eq!(fake_get(&rt, "reader_destroy"), 0, "faulted exe must skip reader_destroy");
        rt.shut_down().unwrap();
    }

    #[test]
    fn gpu_doorbell_endpoints_validation_fails_closed() {
        let valid = HsaGpuDoorbellEndpoints {
            ring_base_addr: 0x7f00_0000_0000,
            ring_mask: 4095,
            write_dispatch_id_ptr: 0x7f00_0004_0038,
            hardware_doorbell_ptr: 0x7f00_0008_0000,
            doorbell_kind: -1,
        };
        assert!(valid.validate_for_gpu_self_enqueue().is_ok());

        let mut bad_kind = valid;
        bad_kind.doorbell_kind = 1; // USER signal, not hardware doorbell
        assert!(bad_kind.validate_for_gpu_self_enqueue().is_err());

        let mut bad_ptr = valid;
        bad_ptr.hardware_doorbell_ptr = 0;
        assert!(bad_ptr.validate_for_gpu_self_enqueue().is_err());

        let mut bad_mask = valid;
        bad_mask.ring_mask = 100; // 101 is not power of two
        assert!(bad_mask.validate_for_gpu_self_enqueue().is_err());
    }

    #[test]
    fn ring_budget_rejects_impossible_reservations() {
        // A zero reservation is a caller bug; a reservation larger than the
        // whole ring can never drain.
        let err = validate_autonomous_ring_budget(1024, 0, 0, 0).unwrap_err();
        assert!(matches!(err, HalError::ArenaOom { requested: 0, remaining: 1024 }));
        let err = validate_autonomous_ring_budget(1024, 0, 0, 1025).unwrap_err();
        assert!(matches!(
            err,
            HalError::ArenaOom { requested: 1025, remaining: 1024 }
        ));
        // Reserving the entire ring is legal when nothing is inflight.
        assert!(validate_autonomous_ring_budget(1024, 0, 0, 1024).unwrap());
    }

    #[test]
    fn ring_budget_reports_free_vs_full() {
        // Empty ring: 33 packets fit in a 1024-slot ring.
        assert!(validate_autonomous_ring_budget(1024, 500, 500, 33).unwrap());
        // 100 packets inflight: 924 free, so 924 fits exactly.
        assert!(validate_autonomous_ring_budget(1024, 600, 500, 924).unwrap());
        // One packet more than free: caller must wait for read_idx.
        assert!(!validate_autonomous_ring_budget(1024, 600, 500, 925).unwrap());
        // Fully inflight ring with a 1-packet reservation.
        assert!(!validate_autonomous_ring_budget(1024, 1024, 0, 1).unwrap());
    }

    #[test]
    fn ring_budget_handles_write_index_wrap() {
        // write_idx wrapped past u64::MAX: 1000 packets still inflight.
        let read = 9000u64;
        let write = 9000u64.wrapping_add(1000);
        assert!(validate_autonomous_ring_budget(1024, write, read, 24).unwrap());
        assert!(!validate_autonomous_ring_budget(1024, write, read, 25).unwrap());
        // write_idx numerically below read_idx after the counter wraps:
        // read = u64::MAX - 2, write = 2 means exactly 5 packets inflight.
        let read = u64::MAX.wrapping_sub(2);
        let write = 2u64;
        assert!(validate_autonomous_ring_budget(1024, write, read, 1019).unwrap());
        assert!(!validate_autonomous_ring_budget(1024, write, read, 1020).unwrap());
        // read_idx itself sits in the wrapped region.
        let read = 5u64.wrapping_sub(1000);
        assert!(!validate_autonomous_ring_budget(1024, 5, read, 25).unwrap());
    }
}
