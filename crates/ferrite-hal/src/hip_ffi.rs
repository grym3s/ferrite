//! Dynamic `libamdhip64` FFI for the discrete `gfx1201` (R9700) HAL.
//!
//! Loads the HIP runtime at run time via `libloading` (never link-time), resolves
//! the 21 entry points this crate needs, and exposes:
//! - strict `select_gfx1201_device()` enumeration (never hardcodes device 0),
//! - [`AllocationCounters`] enforcing `0` steady-state allocations after `freeze()`,
//! - RAII guards [`VramBuffer`] / [`HipStreamGuard`] / [`HipModuleGuard`] /
//!   [`HipGraphGuard`] / [`HipGraphExecGuard`] with fail-stop teardown
//!   (`mark_faulted` skips the release call after a failed
//!   `hipDeviceSynchronize`, preventing ROCm 10.1 teardown UAF/hangs),
//! - Wave 15 Slice A HIP Graph capture/replay (`hipStreamBeginCapture` ->
//!   `hipStreamEndCapture` -> `hipGraphInstantiate` -> `hipGraphLaunch`;
//!   every signature verified against
//!   `/opt/rocm10/core-10.1/include/hip/hip_runtime_api.h`),
//! - [`launch_kernel`] packing parameters through [`KernelArgs::as_param_ptrs`]
//!   (`kernelParams[i] = &arg`, never a raw device pointer value).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use libloading::{Library, Symbol};

use crate::kernel_args::KernelArgs;
use crate::{HalError, is_gfx1201_arch};

/// `hipError_t::hipSuccess`.
pub const HIP_SUCCESS: i32 = 0;
/// `hipError_t::hipErrorInvalidValue`.
pub const HIP_ERROR_INVALID_VALUE: i32 = 1;
/// `hipEventCreateWithFlags`: disable timing (fast sync/capture fork-join).
pub const HIP_EVENT_DISABLE_TIMING: c_uint = 0x2;
/// `hipHostRegister`: default flags (portable + mapped).
pub const HIP_HOST_REGISTER_DEFAULT: u32 = 0x00;
/// `hipHostRegister`: memory is considered registered by all contexts.
pub const HIP_HOST_REGISTER_PORTABLE: u32 = 0x01;
/// `hipHostRegister`: map the allocation into the address space for the current device.
pub const HIP_HOST_REGISTER_MAPPED: u32 = 0x02;
/// `hipHostRegister`: register host memory as read-only for the device.
pub const HIP_HOST_REGISTER_READ_ONLY: u32 = 0x08;

/// Mirror of the ROCm 10.1 `hipStreamCaptureMode` enum
/// (`hip_runtime_api.h`: `hipStreamCaptureModeGlobal = 0`,
/// `hipStreamCaptureModeThreadLocal` = 1, `hipStreamCaptureModeRelaxed` = 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum HipStreamCaptureMode {
    /// `hipStreamCaptureModeGlobal` (0): capture blocks every potentially
    /// unsafe API call on any thread.
    Global = 0,
    /// `hipStreamCaptureModeThreadLocal` (1): capture blocks only the
    /// capturing thread's unsafe calls (the live backend's mode).
    ThreadLocal = 1,
    /// `hipStreamCaptureModeRelaxed` (2): no unsafe-call blocking.
    Relaxed = 2,
}

/// Candidate library names, tried in order by [`HipRuntime::load`].
pub const LIBAMDHIP_CANDIDATES: [&str; 5] = [
    "libamdhip64.so.7",
    "libamdhip64.so",
    "/opt/rocm/lib/libamdhip64.so",
    "/opt/rocm/core-10.1/lib/libamdhip64.so",
    // Host fallback: this machine ships ROCm 10.1 under /opt/rocm10.
    "/opt/rocm10/core-10.1/lib/libamdhip64.so",
];

/// Mirror of the ROCm 10.1 `hipDeviceProp_t` (the `R0600` struct the header
/// `#define`s `hipGetDeviceProperties` to). Only the fields this crate reads are
/// named; everything between `gcnArchName` and the struct end is over-padded so
/// the C writer can never run past the end of this Rust value.
#[repr(C)]
pub struct HipDeviceProps {
    pub name: [c_char; 256],
    pub uuid: [c_char; 16], // hipUUID { char bytes[16] }
    pub luid: [c_char; 8],
    pub luid_device_node_mask: c_uint,
    pub total_global_mem: usize,
    pub shared_mem_per_block: usize,
    pub regs_per_block: c_int,
    pub warp_size: c_int,
    pub mem_pitch: usize,
    pub max_threads_per_block: c_int,
    pub max_threads_dim: [c_int; 3],
    pub max_grid_size: [c_int; 3],
    pub clock_rate: c_int,
    pub total_const_mem: usize,
    pub major: c_int,
    pub minor: c_int,
    pub texture_alignment: usize,
    pub texture_pitch_alignment: usize,
    pub device_overlap: c_int,
    pub multi_processor_count: c_int,
    pub kernel_exec_timeout_enabled: c_int,
    pub integrated: c_int,
    pub can_map_host_memory: c_int,
    pub compute_mode: c_int,
    pub max_texture_1d: c_int,
    pub max_texture_1d_mipmap: c_int,
    pub max_texture_1d_linear: c_int,
    pub max_texture_2d: [c_int; 2],
    pub max_texture_2d_mipmap: [c_int; 2],
    pub max_texture_2d_linear: [c_int; 3],
    pub max_texture_2d_gather: [c_int; 2],
    pub max_texture_3d: [c_int; 3],
    pub max_texture_3d_alt: [c_int; 3],
    pub max_texture_cubemap: c_int,
    pub max_texture_1d_layered: [c_int; 2],
    pub max_texture_2d_layered: [c_int; 3],
    pub max_texture_cubemap_layered: [c_int; 2],
    pub max_surface_1d: c_int,
    pub max_surface_2d: [c_int; 2],
    pub max_surface_3d: [c_int; 3],
    pub max_surface_1d_layered: [c_int; 2],
    pub max_surface_2d_layered: [c_int; 3],
    pub max_surface_cubemap: c_int,
    pub max_surface_cubemap_layered: [c_int; 2],
    pub surface_alignment: usize,
    pub concurrent_kernels: c_int,
    pub ecc_enabled: c_int,
    pub pci_bus_id: c_int,
    pub pci_device_id: c_int,
    pub pci_domain_id: c_int,
    pub tcc_driver: c_int,
    pub async_engine_count: c_int,
    pub unified_addressing: c_int,
    pub memory_clock_rate: c_int,
    pub memory_bus_width: c_int,
    pub l2_cache_size: c_int,
    pub persisting_l2_cache_max_size: c_int,
    pub max_threads_per_multi_processor: c_int,
    pub stream_priorities_supported: c_int,
    pub global_l1_cache_supported: c_int,
    pub local_l1_cache_supported: c_int,
    pub shared_mem_per_multiprocessor: usize,
    pub regs_per_multiprocessor: c_int,
    pub managed_memory: c_int,
    pub is_multi_gpu_board: c_int,
    pub multi_gpu_board_group_id: c_int,
    pub host_native_atomic_supported: c_int,
    pub single_to_double_precision_perf_ratio: c_int,
    pub pageable_memory_access: c_int,
    pub concurrent_managed_access: c_int,
    pub compute_preemption_supported: c_int,
    pub can_use_host_pointer_for_registered_mem: c_int,
    pub cooperative_launch: c_int,
    pub cooperative_multi_device_launch: c_int,
    pub shared_mem_per_block_optin: usize,
    pub pageable_memory_access_uses_host_page_tables: c_int,
    pub direct_managed_mem_access_from_host: c_int,
    pub max_blocks_per_multi_processor: c_int,
    pub access_policy_max_window_size: c_int,
    pub reserved_shared_mem_per_block: usize,
    pub host_register_supported: c_int,
    pub sparse_hip_array_supported: c_int,
    pub host_register_read_only_supported: c_int,
    pub timeline_semaphore_interop_supported: c_int,
    pub memory_pools_supported: c_int,
    pub gpu_direct_rdma_supported: c_int,
    pub gpu_direct_rdma_flush_writes_options: c_uint,
    pub gpu_direct_rdma_writes_ordering: c_int,
    pub memory_pool_supported_handle_types: c_uint,
    pub deferred_mapping_hip_array_supported: c_int,
    pub ipc_event_supported: c_int,
    pub cluster_launch: c_int,
    pub unified_function_pointers: c_int,
    pub reserved: [c_int; 63],
    pub hip_reserved: [c_int; 32],
    pub gcn_arch_name: [c_char; 256],
    // Trailing HIP-only fields (over-padded; never read here).
    pub max_shared_mem_per_multi_processor: usize,
    pub clock_instruction_rate: c_int,
    pub arch_pad: [c_char; 64], // hipDeviceArch_t bitfields + slack
    pub hdp_mem_flush_cntl: *mut c_uint,
    pub hdp_reg_flush_cntl: *mut c_uint,
    pub coop_multi_device_unmatched_func: c_int,
    pub coop_multi_device_unmatched_grid_dim: c_int,
    pub coop_multi_device_unmatched_block_dim: c_int,
    pub coop_multi_device_unmatched_shared_mem: c_int,
    pub is_large_bar: c_int,
    pub asic_revision: c_int,
}

const _: () = {
    // Pin ROCm 10.1 hipDeviceProp_t (hipGetDevicePropertiesR0600) ABI offsets.
    assert!(std::mem::offset_of!(HipDeviceProps, name) == 0);
    assert!(std::mem::offset_of!(HipDeviceProps, total_global_mem) == 288);
    assert!(std::mem::offset_of!(HipDeviceProps, warp_size) == 308);
    assert!(std::mem::offset_of!(HipDeviceProps, multi_processor_count) == 388);
    assert!(std::mem::offset_of!(HipDeviceProps, pci_bus_id) == 584);
    assert!(std::mem::offset_of!(HipDeviceProps, pci_device_id) == 588);
    assert!(std::mem::offset_of!(HipDeviceProps, gcn_arch_name) == 1160);
};

impl Default for HipDeviceProps {
    /// Every field is an integer, raw pointer, or char array, so all-zero is
    /// a valid value; arrays above 32 elements lack std `Default` impls.
    fn default() -> Self {
        unsafe { std::mem::MaybeUninit::<Self>::zeroed().assume_init() }
    }
}

/// Read a NUL-terminated C string field out of a props struct.
fn cstr_field(bytes: &[c_char; 256]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(unsafe {
        std::slice::from_raw_parts(bytes.as_ptr().cast::<u8>(), end)
    })
    .into_owned()
}

impl HipDeviceProps {
    /// `name` as a Rust string.
    pub fn device_name(&self) -> String {
        cstr_field(&self.name)
    }

    /// `gcnArchName` as a Rust string (e.g. `gfx1201:sramecc+:xnack-`).
    pub fn gcn_arch_name(&self) -> String {
        cstr_field(&self.gcn_arch_name)
    }
}

// ---------------------------------------------------------------------------
// Raw function pointer types (exact C signatures from hip_runtime_api.h).
// ---------------------------------------------------------------------------

type FnGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
type FnGetDeviceProperties = unsafe extern "C" fn(*mut HipDeviceProps, c_int) -> c_int;
type FnSetDevice = unsafe extern "C" fn(c_int) -> c_int;
type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type FnFree = unsafe extern "C" fn(*mut c_void) -> c_int;
// Wave 47B: pinned (page-locked) host staging. hipHostAlloc(void**, size_t,
// unsigned flags) / hipHostFree(void*) per hip_runtime_api.h.
type FnHostAlloc = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int;
type FnHostRegister = unsafe extern "C" fn(*mut c_void, usize, c_uint) -> c_int;
type FnHostUnregister = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> c_int;
type FnMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int;
type FnStreamCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type FnStreamDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnStreamSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnDeviceSynchronize = unsafe extern "C" fn() -> c_int;
type FnModuleLoad = unsafe extern "C" fn(*mut *mut c_void, *const c_char) -> c_int;
type FnModuleUnload = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnModuleGetFunction = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type FnModuleLaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    usize,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
// Wave 15 Slice A: HIP Graph capture/replay entry points. Signatures verified
// against /opt/rocm10/core-10.1/include/hip/hip_runtime_api.h:
// hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode),
// hipStreamEndCapture(hipStream_t, hipGraph_t*),
// hipGraphInstantiate(hipGraphExec_t*, hipGraph_t, hipGraphNode_t*, char*, size_t),
// hipGraphLaunch(hipGraphExec_t, hipStream_t),
// hipGraphDestroy(hipGraph_t), hipGraphExecDestroy(hipGraphExec_t).
type FnStreamBeginCapture = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type FnStreamEndCapture = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int;
type FnGraphInstantiate =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut c_void, *mut c_char, usize) -> c_int;
type FnGraphLaunch = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnGraphDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnGraphExecDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
// Wave 69A: HIP event lifecycle & stream ordering for multi-stream hipGraph
// fork/join and async restore overlap.
type FnEventCreateWithFlags = unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int;
type FnEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnStreamWaitEvent = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
type FnEventSynchronize = unsafe extern "C" fn(*mut c_void) -> c_int;

/// Resolve one symbol; errors name the missing entry point.
fn resolve<T>(lib: &Library, name: &'static str) -> Result<T, String>
where
    T: Copy,
{
    let sym: Symbol<T> = unsafe { lib.get::<T>(name.as_bytes()) }
        .map_err(|e| e.to_string())?;
    Ok(*sym)
}

/// Loaded HIP runtime plus every resolved entry point. Clone cheaply via `Arc`.
pub struct HipRuntime {
    library: Library,
    lib_name: &'static str,
    f_get_device_count: FnGetDeviceCount,
    f_get_device_properties: FnGetDeviceProperties,
    f_set_device: FnSetDevice,
    f_malloc: FnMalloc,
    f_free: FnFree,
    // Wave 47B: SOFT-resolved (test shims predating pinned-host support load
    // without them; libamdhip64 always exports both). `host_alloc` errors
    // with a named message when unresolved.
    f_host_alloc: Option<FnHostAlloc>,
    f_host_malloc: Option<FnHostAlloc>,
    f_host_free: Option<FnFree>,
    f_host_register: Option<FnHostRegister>,
    f_host_unregister: Option<FnHostUnregister>,
    f_memcpy_htod_async: FnMemcpyAsync,
    f_memcpy_dtoh_async: FnMemcpyAsync,
    f_memcpy_dtod_async: Option<FnMemcpyAsync>,
    // Wave 83: SOFT-resolved hipMemsetAsync (GPU-speed VRAM zeroing without OCuLink H2D).
    f_memset_async: Option<FnMemsetAsync>,
    f_stream_create: FnStreamCreate,
    f_stream_destroy: FnStreamDestroy,
    f_stream_synchronize: FnStreamSynchronize,
    f_device_synchronize: FnDeviceSynchronize,
    f_module_load: FnModuleLoad,
    f_module_unload: FnModuleUnload,
    f_module_get_function: FnModuleGetFunction,
    f_module_launch_kernel: FnModuleLaunchKernel,
    // Wave 15 Slice A: HIP Graph capture/replay entry points.
    f_stream_begin_capture: FnStreamBeginCapture,
    f_stream_end_capture: FnStreamEndCapture,
    f_graph_instantiate: FnGraphInstantiate,
    f_graph_launch: FnGraphLaunch,
    f_graph_destroy: FnGraphDestroy,
    f_graph_exec_destroy: FnGraphExecDestroy,
    // Wave 69A: SOFT-resolved HIP event ops (test shims predating event
    // support still load; libamdhip64 always exports all four).
    f_event_create_with_flags: Option<FnEventCreateWithFlags>,
    f_event_destroy: Option<FnEventDestroy>,
    f_event_record: Option<FnEventRecord>,
    f_stream_wait_event: Option<FnStreamWaitEvent>,
    f_event_synchronize: Option<FnEventSynchronize>,
    pub counters: Arc<AllocationCounters>,
}

impl HipRuntime {
    /// Load with the default candidate list (see [`LIBAMDHIP_CANDIDATES`]).
    pub fn load() -> Result<Self, HalError> {
        Self::load_from(&LIBAMDHIP_CANDIDATES)
    }

    /// Try each candidate in order; the first that opens AND resolves every
    /// symbol wins. Returns [`HalError::LibraryLoad`] listing every failure.
    pub fn load_from(candidates: &[&'static str]) -> Result<Self, HalError> {
        let first = candidates.first().copied().unwrap_or("libamdhip64.so");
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
        let f_get_device_count = s!(FnGetDeviceCount, "hipGetDeviceCount");
        let f_get_device_properties = s!(FnGetDeviceProperties, "hipGetDevicePropertiesR0600");
        let f_set_device = s!(FnSetDevice, "hipSetDevice");
        let f_malloc = s!(FnMalloc, "hipMalloc");
        let f_free = s!(FnFree, "hipFree");
        // Wave 47B: soft resolution (see the struct fields).
        let f_host_alloc = resolve::<FnHostAlloc>(&library, "hipHostAlloc").ok();
        let f_host_malloc = resolve::<FnHostAlloc>(&library, "hipHostMalloc").ok();
        let f_host_free = resolve::<FnFree>(&library, "hipHostFree").ok();
        let f_host_register = resolve::<FnHostRegister>(&library, "hipHostRegister").ok();
        let f_host_unregister = resolve::<FnHostUnregister>(&library, "hipHostUnregister").ok();
        let f_memcpy_htod_async = s!(FnMemcpyAsync, "hipMemcpyHtoDAsync");
        let f_memcpy_dtoh_async = s!(FnMemcpyAsync, "hipMemcpyDtoHAsync");
        let f_memcpy_dtod_async = resolve::<FnMemcpyAsync>(&library, "hipMemcpyDtoDAsync").ok();
        let f_memset_async = resolve::<FnMemsetAsync>(&library, "hipMemsetAsync").ok();
        let f_stream_create = s!(FnStreamCreate, "hipStreamCreate");
        let f_stream_destroy = s!(FnStreamDestroy, "hipStreamDestroy");
        let f_stream_synchronize = s!(FnStreamSynchronize, "hipStreamSynchronize");
        let f_device_synchronize = s!(FnDeviceSynchronize, "hipDeviceSynchronize");
        let f_module_load = s!(FnModuleLoad, "hipModuleLoad");
        let f_module_unload = s!(FnModuleUnload, "hipModuleUnload");
        let f_module_get_function = s!(FnModuleGetFunction, "hipModuleGetFunction");
        let f_module_launch_kernel = s!(FnModuleLaunchKernel, "hipModuleLaunchKernel");
        let f_stream_begin_capture = s!(FnStreamBeginCapture, "hipStreamBeginCapture");
        let f_stream_end_capture = s!(FnStreamEndCapture, "hipStreamEndCapture");
        let f_graph_instantiate = s!(FnGraphInstantiate, "hipGraphInstantiate");
        let f_graph_launch = s!(FnGraphLaunch, "hipGraphLaunch");
        let f_graph_destroy = s!(FnGraphDestroy, "hipGraphDestroy");
        let f_graph_exec_destroy = s!(FnGraphExecDestroy, "hipGraphExecDestroy");
        // Wave 69A: soft resolution for HIP events.
        let f_event_create_with_flags =
            resolve::<FnEventCreateWithFlags>(&library, "hipEventCreateWithFlags").ok();
        let f_event_destroy = resolve::<FnEventDestroy>(&library, "hipEventDestroy").ok();
        let f_event_record = resolve::<FnEventRecord>(&library, "hipEventRecord").ok();
        let f_stream_wait_event = resolve::<FnStreamWaitEvent>(&library, "hipStreamWaitEvent").ok();
        let f_event_synchronize =
            resolve::<FnEventSynchronize>(&library, "hipEventSynchronize").ok();
        Ok(Self {
            library,
            lib_name: name,
            f_get_device_count,
            f_get_device_properties,
            f_set_device,
            f_malloc,
            f_free,
            f_host_alloc,
            f_host_malloc,
            f_host_free,
            f_host_register,
            f_host_unregister,
            f_memcpy_htod_async,
            f_memcpy_dtoh_async,
            f_memcpy_dtod_async,
            f_memset_async,
            f_stream_create,
            f_stream_destroy,
            f_stream_synchronize,
            f_device_synchronize,
            f_module_load,
            f_module_unload,
            f_module_get_function,
            f_module_launch_kernel,
            f_stream_begin_capture,
            f_stream_end_capture,
            f_graph_instantiate,
            f_graph_launch,
            f_graph_destroy,
            f_graph_exec_destroy,
            f_event_create_with_flags,
            f_event_destroy,
            f_event_record,
            f_stream_wait_event,
            f_event_synchronize,
            counters: Arc::new(AllocationCounters::default()),
        })
    }

    /// Name of the candidate that actually loaded (evidence for logs/tests).
    pub fn lib_name(&self) -> &'static str {
        self.lib_name
    }

    /// The underlying `libloading` handle (tests read fake counters through it).
    pub fn library(&self) -> &Library {
        &self.library
    }

    fn hip(&self, op: &'static str, code: i32) -> Result<i32, HalError> {
        if code == HIP_SUCCESS {
            Ok(code)
        } else {
            Err(HalError::Hip { op, code })
        }
    }

    /// `hipGetDeviceCount`.
    pub fn get_device_count(&self) -> Result<usize, HalError> {
        let mut n: c_int = 0;
        let code = unsafe { (self.f_get_device_count)(&mut n) };
        self.hip("hipGetDeviceCount", code)?;
        Ok(n.max(0) as usize)
    }

    /// `hipGetDeviceProperties` for one device index.
    pub fn get_device_properties(&self, device: c_int) -> Result<HipDeviceProps, HalError> {
        let mut props = HipDeviceProps::default();
        let code = unsafe { (self.f_get_device_properties)(&mut props, device) };
        self.hip("hipGetDeviceProperties", code)?;
        Ok(props)
    }

    /// `hipSetDevice`.
    pub fn set_device(&self, device: c_int) -> Result<(), HalError> {
        let code = unsafe { (self.f_set_device)(device) };
        self.hip("hipSetDevice", code).map(|_| ())
    }

    /// `hipFree` for a raw device pointer (used by [`VramBuffer`] teardown).
    pub fn free_raw(&self, ptr: *mut c_void) -> Result<(), HalError> {
        let code = unsafe { (self.f_free)(ptr) };
        self.hip("hipFree", code).map(|_| ())
    }

    /// `hipHostMalloc` (or `hipHostAlloc` fallback in test shims) with explicit
    /// HIP flags (`HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT`, etc.).
    pub fn host_alloc_flags(&self, bytes: usize, flags: c_uint) -> Result<*mut c_void, HalError> {
        let (f, name) = if let Some(fm) = self.f_host_malloc {
            (fm, "hipHostMalloc")
        } else if let Some(fa) = self.f_host_alloc {
            (fa, "hipHostAlloc")
        } else {
            return Err(HalError::LibraryLoad {
                lib: self.lib_name,
                msg: "hipHostMalloc/hipHostAlloc: symbol not resolved".to_string(),
            });
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code = unsafe { f(&mut ptr, bytes, flags) };
        self.hip(name, code)?;
        Ok(ptr)
    }

    /// `hipHostAlloc` (page-locked host memory, default flags). Returns the
    /// raw pointer; wrap it in [`PinnedHost`] for RAII teardown. Errors with
    /// a named message when the loaded library does not export the symbol
    /// (test shims only — libamdhip64 always exports it).
    pub fn host_alloc(&self, bytes: usize) -> Result<*mut c_void, HalError> {
        self.host_alloc_flags(bytes, 0)
    }

    /// `hipHostFree` for a [`PinnedHost`] / `host_alloc` pointer.
    pub fn host_free(&self, ptr: *mut c_void) -> Result<(), HalError> {
        let f = self.f_host_free.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipHostFree: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(ptr) };
        self.hip("hipHostFree", code).map(|_| ())
    }

    /// True if soft-resolved `hipHostRegister` and `hipHostUnregister` are available.
    pub fn has_host_register(&self) -> bool {
        self.f_host_register.is_some() && self.f_host_unregister.is_some()
    }

    /// `hipHostRegister`: page-lock an existing host memory range for DMA.
    ///
    /// # Safety
    /// `ptr` must point to a valid host allocation of at least `bytes` bytes
    /// that stays mapped until [`Self::host_unregister`] completes.
    pub unsafe fn host_register(
        &self,
        ptr: *mut c_void,
        bytes: usize,
        flags: u32,
    ) -> Result<(), HalError> {
        let f = self.f_host_register.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipHostRegister: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(ptr, bytes, flags as c_uint) };
        self.hip("hipHostRegister", code).map(|_| ())
    }

    /// `hipHostUnregister`: unpin a range previously registered via [`Self::host_register`].
    ///
    /// # Safety
    /// `ptr` must be a host pointer previously registered via [`Self::host_register`]
    /// with no in-flight GPU work referencing it.
    pub unsafe fn host_unregister(&self, ptr: *mut c_void) -> Result<(), HalError> {
        let f = self.f_host_unregister.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipHostUnregister: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(ptr) };
        self.hip("hipHostUnregister", code).map(|_| ())
    }

    /// `hipMemcpyHtoDAsync` on `stream`.
    pub fn memcpy_htod_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), HalError> {
        let code = unsafe { (self.f_memcpy_htod_async)(dst, src, bytes, stream) };
        self.hip("hipMemcpyHtoDAsync", code).map(|_| ())
    }

    /// `hipMemcpyDtoHAsync` on `stream`.
    pub fn memcpy_dtoh_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), HalError> {
        let code = unsafe { (self.f_memcpy_dtoh_async)(dst, src, bytes, stream) };
        self.hip("hipMemcpyDtoHAsync", code).map(|_| ())
    }

    /// `hipMemcpyDtoDAsync` on `stream`.
    pub fn memcpy_dtod_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), HalError> {
        let f = self.f_memcpy_dtod_async.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipMemcpyDtoDAsync: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(dst, src, bytes, stream) };
        self.hip("hipMemcpyDtoDAsync", code).map(|_| ())
    }

    /// True if soft-resolved `hipMemsetAsync` is available.
    pub fn has_memset_async(&self) -> bool {
        self.f_memset_async.is_some()
    }

    /// `hipMemsetAsync` on `stream`.
    pub fn memset_async(
        &self,
        dst: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), HalError> {
        let f = self.f_memset_async.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipMemsetAsync: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(dst, value, bytes, stream) };
        self.hip("hipMemsetAsync", code).map(|_| ())
    }

    /// `hipStreamSynchronize`.
    pub fn stream_synchronize(&self, stream: *mut c_void) -> Result<(), HalError> {
        let code = unsafe { (self.f_stream_synchronize)(stream) };
        self.hip("hipStreamSynchronize", code).map(|_| ())
    }

    /// True if all four soft-resolved HIP event entry points are available.
    pub fn has_event_ops(&self) -> bool {
        self.f_event_create_with_flags.is_some()
            && self.f_event_destroy.is_some()
            && self.f_event_record.is_some()
            && self.f_stream_wait_event.is_some()
    }

    /// `hipEventCreateWithFlags`.
    pub fn event_create_with_flags(&self, flags: c_uint) -> Result<*mut c_void, HalError> {
        let f = self.f_event_create_with_flags.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipEventCreateWithFlags: symbol not resolved".to_string(),
        })?;
        let mut event: *mut c_void = std::ptr::null_mut();
        let code = unsafe { f(&mut event, flags) };
        self.hip("hipEventCreateWithFlags", code)?;
        Ok(event)
    }

    /// `hipEventDestroy`.
    pub fn event_destroy(&self, event: *mut c_void) -> Result<(), HalError> {
        let f = self.f_event_destroy.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipEventDestroy: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(event) };
        self.hip("hipEventDestroy", code).map(|_| ())
    }

    /// `hipEventRecord`.
    pub fn event_record(&self, event: *mut c_void, stream: *mut c_void) -> Result<(), HalError> {
        let f = self.f_event_record.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipEventRecord: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(event, stream) };
        self.hip("hipEventRecord", code).map(|_| ())
    }

    /// Whether `hipEventSynchronize` is resolved alongside the event ops.
    pub fn has_event_sync(&self) -> bool {
        self.has_event_ops() && self.f_event_synchronize.is_some()
    }

    /// `hipEventSynchronize`.
    pub fn event_synchronize(&self, event: *mut c_void) -> Result<(), HalError> {
        let f = self.f_event_synchronize.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipEventSynchronize: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(event) };
        self.hip("hipEventSynchronize", code).map(|_| ())
    }

    /// `hipStreamWaitEvent`.
    pub fn stream_wait_event(
        &self,
        stream: *mut c_void,
        event: *mut c_void,
        flags: c_uint,
    ) -> Result<(), HalError> {
        let f = self.f_stream_wait_event.ok_or_else(|| HalError::LibraryLoad {
            lib: self.lib_name,
            msg: "hipStreamWaitEvent: symbol not resolved".to_string(),
        })?;
        let code = unsafe { f(stream, event, flags) };
        self.hip("hipStreamWaitEvent", code).map(|_| ())
    }

    /// Wave 42B: `hipStreamBeginCapture` on a RAW stream handle (the
    /// DFlash2 runner owns a borrowed stream, not a `HipStreamGuard`).
    /// Same semantics as [`HipStreamGuard::begin_capture`].
    pub fn stream_begin_capture_raw(
        &self,
        stream: *mut c_void,
        mode: HipStreamCaptureMode,
    ) -> Result<(), HalError> {
        let code = unsafe { (self.f_stream_begin_capture)(stream, mode as c_int) };
        self.hip("hipStreamBeginCapture", code).map(|_| ())
    }

    /// Wave 42B: `hipStreamEndCapture` on a RAW stream handle; returns the
    /// recorded graph as an RAII [`HipGraphGuard`]. Associated function
    /// because the guard needs the caller's `Arc<HipRuntime>`.
    pub fn stream_end_capture_raw(
        rt: &Arc<HipRuntime>,
        stream: *mut c_void,
    ) -> Result<HipGraphGuard, HalError> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (rt.f_stream_end_capture)(stream, &mut graph) };
        rt.hip("hipStreamEndCapture", code)?;
        Ok(HipGraphGuard {
            rt: rt.clone(),
            graph,
            faulted: false,
        })
    }

    /// `hipDeviceSynchronize`.
    pub fn device_synchronize(&self) -> Result<(), HalError> {
        let code = unsafe { (self.f_device_synchronize)() };
        self.hip("hipDeviceSynchronize", code).map(|_| ())
    }

    /// `hipModuleLoad` from a `.hsaco` file path.
    pub fn module_load(&self, path: &CStr) -> Result<*mut c_void, HalError> {
        let mut module: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.f_module_load)(&mut module, path.as_ptr()) };
        self.hip("hipModuleLoad", code)?;
        Ok(module)
    }

    /// `hipModuleUnload`.
    pub fn module_unload(&self, module: *mut c_void) -> Result<(), HalError> {
        let code = unsafe { (self.f_module_unload)(module) };
        self.hip("hipModuleUnload", code).map(|_| ())
    }

    /// `hipModuleGetFunction` by kernel name.
    pub fn module_get_function(
        &self,
        module: *mut c_void,
        name: &CStr,
    ) -> Result<*mut c_void, HalError> {
        let mut func: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.f_module_get_function)(&mut func, module, name.as_ptr()) };
        self.hip("hipModuleGetFunction", code)?;
        Ok(func)
    }

    /// Raw `hipModuleLaunchKernel`; normally called through [`launch_kernel`].
    #[allow(clippy::too_many_arguments)]
    pub fn module_launch_kernel_raw(
        &self,
        function: *mut c_void,
        grid: [c_uint; 3],
        block: [c_uint; 3],
        lds_bytes: usize,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
    ) -> Result<(), HalError> {
        let code = unsafe {
            (self.f_module_launch_kernel)(
                function,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                lds_bytes,
                stream,
                kernel_params,
                std::ptr::null_mut(),
            )
        };
        self.hip("hipModuleLaunchKernel", code).map(|_| ())
    }
}

// ---------------------------------------------------------------------------
// Allocation counters (zero-alloc steady state).
// ---------------------------------------------------------------------------

/// Atomic counters enforcing the zero-allocation steady state: after
/// [`AllocationCounters::freeze`], every `hipMalloc` through the runtime is
/// rejected with [`HalError::SteadyStateAlloc`]. `hipFree` stays legal after
/// freeze because teardown is not a steady-state allocation.
#[derive(Debug, Default)]
pub struct AllocationCounters {
    hip_malloc: AtomicU64,
    hip_free: AtomicU64,
    live_bytes: AtomicU64,
    frozen: AtomicBool,
}

impl AllocationCounters {
    /// Record one `hipMalloc` of `bytes`; `Err` once frozen.
    pub fn record_malloc(&self, bytes: u64) -> Result<(), HalError> {
        if self.frozen.load(Ordering::Acquire) {
            return Err(HalError::SteadyStateAlloc { kind: "hipMalloc" });
        }
        self.hip_malloc.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Roll back one [`record_malloc`] after a failed `hipMalloc`.
    pub fn undo_malloc(&self, bytes: u64) {
        self.hip_malloc.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// Record one `hipFree` of `bytes` (legal before and after freeze).
    pub fn record_free(&self, bytes: u64) {
        self.hip_free.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(bytes.min(self.live_bytes.load(Ordering::Relaxed)), Ordering::Relaxed);
    }

    /// Lock the steady state: no further `hipMalloc` is admitted.
    pub fn freeze(&self) {
        self.frozen.store(true, Ordering::Release);
    }

    /// Wave 32A: reopen the setup window (a one-time, caller-documented
    /// setup allocation such as the DFlash2 snapshot planes happens after
    /// the trunk constructor froze the counters).
    pub fn unfreeze(&self) {
        self.frozen.store(false, Ordering::Release);
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen.load(Ordering::Acquire)
    }

    pub fn malloc_count(&self) -> u64 {
        self.hip_malloc.load(Ordering::Relaxed)
    }

    pub fn free_count(&self) -> u64 {
        self.hip_free.load(Ordering::Relaxed)
    }

    pub fn live_bytes(&self) -> u64 {
        self.live_bytes.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// Fail-stop RAII guards.
// ---------------------------------------------------------------------------

/// Fail-stop teardown contract. After a failed `hipDeviceSynchronize` the
/// caller marks every live guard via [`mark_faulted`](FailStop::mark_faulted);
/// `Drop` then skips the release call instead of risking the ROCm 10.1
/// teardown UAF/hang (the `mem::forget(guards)` policy, per-guard).
pub trait FailStop {
    fn mark_faulted(&mut self);
    fn faulted(&self) -> bool;
}

/// RAII `hipMalloc` buffer counted against the runtime's [`AllocationCounters`].
pub struct VramBuffer {
    rt: Arc<HipRuntime>,
    ptr: *mut c_void,
    bytes: usize,
    faulted: bool,
}

impl VramBuffer {
    /// `hipMalloc` `bytes` (counted; rejected after freeze).
    pub fn alloc(rt: &Arc<HipRuntime>, bytes: usize) -> Result<Self, HalError> {
        rt.counters.record_malloc(bytes as u64)?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (rt.f_malloc)(&mut ptr, bytes) };
        if code != HIP_SUCCESS {
            rt.counters.undo_malloc(bytes as u64);
            return Err(HalError::Hip {
                op: "hipMalloc",
                code,
            });
        }
        Ok(Self {
            rt: rt.clone(),
            ptr,
            bytes,
            faulted: false,
        })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl FailStop for VramBuffer {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for VramBuffer {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipFree after a device fault.
        }
        let _ = self.rt.free_raw(self.ptr);
        self.rt.counters.record_free(self.bytes as u64);
    }
}

/// Wave 47B: RAII `hipHostAlloc` page-locked host staging buffer. Copies
/// from pinned memory skip the runtime's pageable bounce staging, so a small
/// async H2D enqueues without an implicit host wait. Not counted in the VRAM
/// counters (host RAM, outside the device arena accounting).
pub struct PinnedHost {
    rt: Arc<HipRuntime>,
    ptr: *mut c_void,
    bytes: usize,
    faulted: bool,
}

/// HIP host-mapped coherent allocation flags (`hip_runtime_api.h`).
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x0000_0002;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;

impl PinnedHost {
    /// `hipHostAlloc` `bytes` with default flags.
    pub fn alloc(rt: &Arc<HipRuntime>, bytes: usize) -> Result<Self, HalError> {
        let ptr = rt.host_alloc(bytes)?;
        Ok(Self { rt: rt.clone(), ptr, bytes, faulted: false })
    }

    /// `hipHostAlloc` with `hipHostMallocMapped | hipHostMallocCoherent` for
    /// zero-syscall GPU <-> CPU coherent mailboxes (Module #3).
    pub fn alloc_coherent(rt: &Arc<HipRuntime>, bytes: usize) -> Result<Self, HalError> {
        let ptr = rt.host_alloc_flags(bytes, HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT)?;
        Ok(Self { rt: rt.clone(), ptr, bytes, faulted: false })
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The buffer as a mutable byte slice (callers re-borrow per use).
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.bytes) }
    }
}

impl FailStop for PinnedHost {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipHostFree after a device fault.
        }
        let _ = self.rt.host_free(self.ptr);
    }
}

/// RAII `hipStreamCreate` handle.
pub struct HipStreamGuard {
    rt: Arc<HipRuntime>,
    stream: *mut c_void,
    faulted: bool,
}

impl HipStreamGuard {
    /// `hipStreamCreate` a default stream.
    pub fn create(rt: &Arc<HipRuntime>) -> Result<Self, HalError> {
        let mut stream: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (rt.f_stream_create)(&mut stream) };
        if code != HIP_SUCCESS {
            return Err(HalError::Hip {
                op: "hipStreamCreate",
                code,
            });
        }
        Ok(Self {
            rt: rt.clone(),
            stream,
            faulted: false,
        })
    }

    pub fn handle(&self) -> *mut c_void {
        self.stream
    }

    /// `hipStreamSynchronize` this stream.
    pub fn synchronize(&self) -> Result<(), HalError> {
        self.rt.stream_synchronize(self.stream)
    }

    /// `hipStreamWaitEvent` on this stream.
    pub fn wait_event(&self, event: &HipEventGuard, flags: c_uint) -> Result<(), HalError> {
        self.rt.stream_wait_event(self.stream, event.handle(), flags)
    }

    /// `hipStreamBeginCapture` on this stream (Wave 15 Slice A). Every
    /// kernel launch enqueued afterwards is recorded into a graph instead
    /// of executing until [`HipStreamGuard::end_capture`] closes the
    /// capture. `mode` selects the unsafe-call interaction policy
    /// ([`HipStreamCaptureMode`]).
    pub fn begin_capture(&self, mode: HipStreamCaptureMode) -> Result<(), HalError> {
        let code = unsafe { (self.rt.f_stream_begin_capture)(self.stream, mode as c_int) };
        self.rt.hip("hipStreamBeginCapture", code).map(|_| ())
    }

    /// `hipStreamEndCapture` on this stream: closes the capture and returns
    /// the recorded graph as a [`HipGraphGuard`] (RAII `hipGraph_t`).
    pub fn end_capture(&self) -> Result<HipGraphGuard, HalError> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.rt.f_stream_end_capture)(self.stream, &mut graph) };
        self.rt.hip("hipStreamEndCapture", code)?;
        Ok(HipGraphGuard {
            rt: self.rt.clone(),
            graph,
            faulted: false,
        })
    }
}

impl FailStop for HipStreamGuard {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for HipStreamGuard {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipStreamDestroy after a device fault.
        }
        let _ = unsafe { (self.rt.f_stream_destroy)(self.stream) };
    }
}

/// RAII `hipEventCreateWithFlags` handle with fail-stop teardown.
pub struct HipEventGuard {
    rt: Arc<HipRuntime>,
    event: *mut c_void,
    faulted: bool,
}

impl HipEventGuard {
    /// `hipEventCreateWithFlags` with explicit `flags`.
    pub fn create(rt: &Arc<HipRuntime>, flags: c_uint) -> Result<Self, HalError> {
        let event = rt.event_create_with_flags(flags)?;
        Ok(Self {
            rt: rt.clone(),
            event,
            faulted: false,
        })
    }

    /// `hipEventCreateWithFlags` with `hipEventDisableTiming` (`0x2`).
    pub fn create_disable_timing(rt: &Arc<HipRuntime>) -> Result<Self, HalError> {
        Self::create(rt, HIP_EVENT_DISABLE_TIMING)
    }

    pub fn handle(&self) -> *mut c_void {
        self.event
    }

    /// `hipEventRecord` onto `stream`.
    pub fn record(&self, stream: &HipStreamGuard) -> Result<(), HalError> {
        self.rt.event_record(self.event, stream.handle())
    }

    /// `hipEventRecord` onto a raw stream handle.
    pub fn record_raw(&self, stream: *mut c_void) -> Result<(), HalError> {
        self.rt.event_record(self.event, stream)
    }

    /// `hipEventSynchronize` on this event.
    pub fn synchronize(&self) -> Result<(), HalError> {
        self.rt.event_synchronize(self.event)
    }
}

impl FailStop for HipEventGuard {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for HipEventGuard {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipEventDestroy after a device fault.
        }
        let _ = self.rt.event_destroy(self.event);
    }
}

/// RAII `hipGraph_t` handle captured by [`HipStreamGuard::end_capture`]
/// (Wave 15 Slice A). Drop calls `hipGraphDestroy` unless the guard was
/// marked faulted (fail-stop teardown policy).
pub struct HipGraphGuard {
    rt: Arc<HipRuntime>,
    graph: *mut c_void,
    faulted: bool,
}

impl HipGraphGuard {
    /// The raw `hipGraph_t` handle (observability / tests).
    pub fn handle(&self) -> *mut c_void {
        self.graph
    }

    /// `hipGraphInstantiate`: build the launchable executable graph.
    /// `pErrorNode` stays null and the log buffer is null/zero-sized (the
    /// header allows both; the live backend never reads an error node).
    pub fn instantiate(&self) -> Result<HipGraphExecGuard, HalError> {
        let mut exec: *mut c_void = std::ptr::null_mut();
        let code =
            unsafe { (self.rt.f_graph_instantiate)(&mut exec, self.graph, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
        self.rt.hip("hipGraphInstantiate", code)?;
        Ok(HipGraphExecGuard {
            rt: self.rt.clone(),
            exec,
            faulted: false,
        })
    }
}

impl FailStop for HipGraphGuard {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for HipGraphGuard {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipGraphDestroy after a device fault.
        }
        let _ = unsafe { (self.rt.f_graph_destroy)(self.graph) };
    }
}

/// RAII `hipGraphExec_t` handle from [`HipGraphGuard::instantiate`]
/// (Wave 15 Slice A). One [`HipGraphExecGuard::launch`] replays the whole
/// captured kernel chain on a stream. Drop calls `hipGraphExecDestroy`
/// unless the guard was marked faulted (fail-stop teardown policy).
pub struct HipGraphExecGuard {
    rt: Arc<HipRuntime>,
    exec: *mut c_void,
    faulted: bool,
}

impl HipGraphExecGuard {
    /// The raw `hipGraphExec_t` handle (observability / tests).
    pub fn handle(&self) -> *mut c_void {
        self.exec
    }

    /// `hipGraphLaunch`: replay the instantiated graph on `stream`. Every
    /// node of the captured chain runs in one enqueue — the Wave 15 Slice A
    /// replacement for N sequential `hipModuleLaunchKernel` calls.
    pub fn launch(&self, stream: &HipStreamGuard) -> Result<(), HalError> {
        let code = unsafe { (self.rt.f_graph_launch)(self.exec, stream.handle()) };
        self.rt.hip("hipGraphLaunch", code).map(|_| ())
    }

    /// Wave 42B: `hipGraphLaunch` on a RAW stream handle (borrowed stream).
    pub fn launch_raw(&self, stream: *mut c_void) -> Result<(), HalError> {
        let code = unsafe { (self.rt.f_graph_launch)(self.exec, stream) };
        self.rt.hip("hipGraphLaunch", code).map(|_| ())
    }
}

impl FailStop for HipGraphExecGuard {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for HipGraphExecGuard {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipGraphExecDestroy after a device fault.
        }
        let _ = unsafe { (self.rt.f_graph_exec_destroy)(self.exec) };
    }
}

/// RAII `hipModuleLoad` handle.
pub struct HipModuleGuard {
    rt: Arc<HipRuntime>,
    module: *mut c_void,
    faulted: bool,
}

impl HipModuleGuard {
    /// `hipModuleLoad` a `.hsaco` file.
    pub fn load(rt: &Arc<HipRuntime>, path: &CStr) -> Result<Self, HalError> {
        let module = rt.module_load(path)?;
        Ok(Self {
            rt: rt.clone(),
            module,
            faulted: false,
        })
    }

    pub fn handle(&self) -> *mut c_void {
        self.module
    }

    /// `hipModuleGetFunction` by kernel name.
    pub fn get_function(&self, name: &CStr) -> Result<HipFunction, HalError> {
        let func = self.rt.module_get_function(self.module, name)?;
        Ok(HipFunction {
            rt: self.rt.clone(),
            func,
            owner: self.module,
        })
    }
}

/// `hipDeviceSynchronize`; on failure, mark every guard faulted so their
/// `Drop` skips the release call (fail-stop policy, AGENTS.md invariant 4).
pub fn device_sync_or_fault_stop(
    rt: &HipRuntime,
    guards: &mut [&mut dyn FailStop],
) -> Result<(), HalError> {
    match rt.device_synchronize() {
        Ok(()) => Ok(()),
        Err(e) => {
            for g in guards.iter_mut() {
                g.mark_faulted();
            }
            Err(e)
        }
    }
}

impl FailStop for HipModuleGuard {
    fn mark_faulted(&mut self) {
        self.faulted = true;
    }
    fn faulted(&self) -> bool {
        self.faulted
    }
}

impl Drop for HipModuleGuard {
    fn drop(&mut self) {
        if self.faulted {
            return; // fail-stop: skip hipModuleUnload after a device fault.
        }
        let _ = self.rt.module_unload(self.module);
    }
}

// ---------------------------------------------------------------------------
// Kernel launch.
// ---------------------------------------------------------------------------

/// A resolved `hipFunction_t` plus the runtime and owning module handle.
pub struct HipFunction {
    rt: Arc<HipRuntime>,
    func: *mut c_void,
    owner: *mut c_void,
}

impl HipFunction {
    pub fn handle(&self) -> *mut c_void {
        self.func
    }

    /// The module handle that owns this function (fail-stop bookkeeping).
    pub fn owner(&self) -> *mut c_void {
        self.owner
    }
}

/// Launch `function` with `grid`/`block` work dimensions, `lds_bytes` of static
/// LDS, on `stream`, passing `args` through [`KernelArgs::as_param_ptrs`].
///
/// Invariant (AGENTS.md): every `kernelParams[i]` slot is the ADDRESS of an
/// argument (`addr_of!`), never a raw device pointer value.
pub fn launch_kernel(
    function: &HipFunction,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    lds_bytes: usize,
    stream: *mut c_void,
    args: &mut KernelArgs,
) -> Result<(), HalError> {
    let mut ptrs = args.as_param_ptrs();
    function.rt.module_launch_kernel_raw(
        function.func,
        grid,
        block,
        lds_bytes,
        stream,
        ptrs.as_mut_ptr(),
    )
}

// ---------------------------------------------------------------------------
// Strict device selection.
// ---------------------------------------------------------------------------

/// A device that passed the `gfx1201` arch check, with its properties.
pub struct SelectedDevice {
    pub index: c_int,
    pub props: HipDeviceProps,
}

/// Enumerate every visible device and return ONLY those whose `gcnArchName`
/// base is `gfx1201` (never hardcodes device 0; accepts `:sramecc+:xnack-`
/// suffixes via [`is_gfx1201_arch`]).
pub fn select_gfx1201_devices(rt: &HipRuntime) -> Result<Vec<SelectedDevice>, HalError> {
    let count = rt.get_device_count()?;
    let mut selected = Vec::new();
    for i in 0..count {
        let props = rt.get_device_properties(i as c_int)?;
        if is_gfx1201_arch(&props.gcn_arch_name()) {
            selected.push(SelectedDevice {
                index: i as c_int,
                props,
            });
        }
    }
    Ok(selected)
}

/// Select the single `gfx1201` device and make it current (`hipSetDevice`).
/// Errors with [`HalError::DeviceNotFound`] when none is visible.
pub fn select_gfx1201_device(rt: &HipRuntime) -> Result<SelectedDevice, HalError> {
    let mut found = select_gfx1201_devices(rt)?;
    if found.len() != 1 {
        return Err(HalError::DeviceNotFound);
    }
    let dev = found.pop().unwrap();
    rt.set_device(dev.index)?;
    Ok(dev)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::ffi::{c_long, CString};
    use std::process::Command;
    use std::sync::{Mutex, OnceLock};

    pub(crate) static FAKE_SO_LOCK: Mutex<()> = Mutex::new(());

    /// Offset of `gcnArchName` inside the mirrored struct (the fake shim
    /// writes the arch name there).
    const GCN_OFF: usize = std::mem::offset_of!(HipDeviceProps, gcn_arch_name);

    /// Compile a fake `libamdhip64` shim so guard/selector/launch tests run
    /// with NO GPU and NO real ROCm present. Device 0 is a gfx1151 decoy;
    /// device 1 is `gfx1201:sramecc+:xnack-` (suffix must still select).
    pub(crate) fn fake_runtime() -> Arc<HipRuntime> {
        static RT: OnceLock<Arc<HipRuntime>> = OnceLock::new();
        RT.get_or_init(|| {
            let dir = std::env::temp_dir();
            let src_path = dir.join("ferrite_hip_ffi_fake.c");
            let so_path = dir.join("ferrite_hip_ffi_fake.so");
            std::fs::write(&src_path, fake_source()).unwrap();
            let ok = Command::new("cc")
                .args(["-shared", "-fPIC", "-x", "c"])
                .arg(&src_path)
                .arg("-o")
                .arg(&so_path)
                .status()
                .expect("cc must exist for the fake-runtime tests");
            assert!(ok.success(), "cc failed to build the fake shim");
            let owned = so_path.to_str().unwrap().to_owned();
            let path: &'static str = Box::leak(owned.into_boxed_str());
            Arc::new(HipRuntime::load_from(&[path]).expect("fake shim must load"))
        })
        .clone()
    }

    fn fake_source() -> String {
        format!(
            r#"
#include <string.h>
long f_malloc_calls, f_free_calls, f_stream_create_calls, f_stream_destroy_calls;
long f_host_alloc_calls, f_host_free_calls;
long f_host_register_calls, f_host_unregister_calls, f_last_host_register_bytes, f_last_host_register_flags;
long f_module_load_calls, f_module_unload_calls, f_launch_calls, f_device_sync_calls;
long f_begin_capture_calls, f_end_capture_calls, f_instantiate_calls;
long f_graph_launch_calls, f_graph_destroy_calls, f_graph_exec_destroy_calls;
long f_event_create_calls, f_event_destroy_calls, f_event_record_calls, f_stream_wait_event_calls;
long f_last_event_flags, f_last_lds, f_set_device;
int f_device_sync_fail;
#define GCN_OFF {GCN_OFF}
static void put(char* base, const char* s) {{
    char* d = base + GCN_OFF; int i = 0;
    while (s[i]) {{ d[i] = s[i]; i++; }}
    d[i] = 0;
}}
int hipGetDeviceCount(int* n) {{ *n = 2; return 0; }}
int hipGetDevicePropertiesR0600(void* p, int idx) {{
    put(p, idx == 1 ? "gfx1201:sramecc+:xnack-" : "gfx1151");
    return 0;
}}
int hipSetDevice(int d) {{ f_set_device = d; return 0; }}
int hipMalloc(void** p, size_t n) {{
    f_malloc_calls++; static char blk[64]; *p = blk; return 0;
}}
int hipFree(void* p) {{ f_free_calls++; return 0; }}
int hipHostAlloc(void** p, size_t n, unsigned flags) {{
    (void)n; (void)flags; f_host_alloc_calls++; static char pblk[64]; *p = pblk; return 0;
}}
int hipHostFree(void* p) {{ (void)p; f_host_free_calls++; return 0; }}
int hipHostRegister(void* p, size_t n, unsigned flags) {{
    (void)p; f_host_register_calls++;
    f_last_host_register_bytes = (long)n;
    f_last_host_register_flags = (long)flags;
    return 0;
}}
int hipHostUnregister(void* p) {{ (void)p; f_host_unregister_calls++; return 0; }}
int hipMemcpyHtoDAsync(void* d, const void* s, size_t n, void* st) {{ return 0; }}
int hipMemcpyDtoHAsync(void* d, const void* s, size_t n, void* st) {{ return 0; }}
int hipStreamCreate(void** s) {{ f_stream_create_calls++; static char st[64]; *s = st; return 0; }}
int hipStreamDestroy(void* s) {{ f_stream_destroy_calls++; return 0; }}
int hipStreamSynchronize(void* s) {{ return 0; }}
int hipDeviceSynchronize(void) {{ f_device_sync_calls++; return f_device_sync_fail; }}
int hipModuleLoad(void** m, const char* f) {{ f_module_load_calls++; static char m2[64]; *m = m2; return 0; }}
int hipModuleUnload(void* m) {{ f_module_unload_calls++; return 0; }}
int hipModuleGetFunction(void** f, void* m, const char* n) {{ static char fn[64]; *f = fn; return 0; }}
int hipModuleLaunchKernel(void* f, unsigned a, unsigned b, unsigned c,
                          unsigned d, unsigned e, unsigned g,
                          size_t lds, void* st, void** kp, void** ex) {{
    f_launch_calls++; f_last_lds = (long)lds; return 0;
}}
int hipStreamBeginCapture(void* st, int mode) {{
    (void)st; (void)mode; f_begin_capture_calls++; return 0;
}}
int hipStreamEndCapture(void* st, void** g) {{
    (void)st; f_end_capture_calls++; static char gr[64]; *g = gr; return 0;
}}
int hipGraphInstantiate(void** ge, void* g, void* en, char* lb, size_t bs) {{
    (void)g; (void)en; (void)lb; (void)bs; f_instantiate_calls++; static char ge2[64]; *ge = ge2; return 0;
}}
int hipGraphLaunch(void* ge, void* st) {{
    (void)ge; (void)st; f_graph_launch_calls++; return 0;
}}
int hipGraphDestroy(void* g) {{ (void)g; f_graph_destroy_calls++; return 0; }}
int hipGraphExecDestroy(void* ge) {{ (void)ge; f_graph_exec_destroy_calls++; return 0; }}
int hipEventCreateWithFlags(void** ev, unsigned flags) {{
    f_event_create_calls++; f_last_event_flags = (long)flags;
    static char evb[8][64]; static unsigned ei = 0;
    *ev = evb[(ei++) & 7u]; return 0;
}}
int hipEventDestroy(void* ev) {{ (void)ev; f_event_destroy_calls++; return 0; }}
int hipEventRecord(void* ev, void* st) {{ (void)ev; (void)st; f_event_record_calls++; return 0; }}
int hipStreamWaitEvent(void* st, void* ev, unsigned flags) {{
    (void)st; (void)ev; (void)flags; f_stream_wait_event_calls++; return 0;
}}
void fake_reset(void) {{
    f_malloc_calls = f_free_calls = f_stream_create_calls = f_stream_destroy_calls = 0;
    f_host_alloc_calls = f_host_free_calls = 0;
    f_host_register_calls = f_host_unregister_calls = 0;
    f_last_host_register_bytes = f_last_host_register_flags = -1;
    f_module_load_calls = f_module_unload_calls = f_launch_calls = f_device_sync_calls = 0;
    f_begin_capture_calls = f_end_capture_calls = f_instantiate_calls = 0;
    f_graph_launch_calls = f_graph_destroy_calls = f_graph_exec_destroy_calls = 0;
    f_event_create_calls = f_event_destroy_calls = f_event_record_calls = f_stream_wait_event_calls = 0;
    f_last_event_flags = f_last_lds = f_set_device = -1; f_device_sync_fail = 0;
}}
void fake_set_device_sync_fail(int v) {{ f_device_sync_fail = v; }}
long fake_get(const char* name) {{
    if (!strcmp(name, "malloc")) return f_malloc_calls;
    if (!strcmp(name, "free")) return f_free_calls;
    if (!strcmp(name, "host_alloc")) return f_host_alloc_calls;
    if (!strcmp(name, "host_free")) return f_host_free_calls;
    if (!strcmp(name, "host_register")) return f_host_register_calls;
    if (!strcmp(name, "host_unregister")) return f_host_unregister_calls;
    if (!strcmp(name, "last_host_register_bytes")) return f_last_host_register_bytes;
    if (!strcmp(name, "last_host_register_flags")) return f_last_host_register_flags;
    if (!strcmp(name, "stream_create")) return f_stream_create_calls;
    if (!strcmp(name, "stream_destroy")) return f_stream_destroy_calls;
    if (!strcmp(name, "module_load")) return f_module_load_calls;
    if (!strcmp(name, "module_unload")) return f_module_unload_calls;
    if (!strcmp(name, "launch")) return f_launch_calls;
    if (!strcmp(name, "device_sync")) return f_device_sync_calls;
    if (!strcmp(name, "last_lds")) return f_last_lds;
    if (!strcmp(name, "set_device")) return f_set_device;
    if (!strcmp(name, "begin_capture")) return f_begin_capture_calls;
    if (!strcmp(name, "end_capture")) return f_end_capture_calls;
    if (!strcmp(name, "instantiate")) return f_instantiate_calls;
    if (!strcmp(name, "graph_launch")) return f_graph_launch_calls;
    if (!strcmp(name, "graph_destroy")) return f_graph_destroy_calls;
    if (!strcmp(name, "graph_exec_destroy")) return f_graph_exec_destroy_calls;
    if (!strcmp(name, "event_create")) return f_event_create_calls;
    if (!strcmp(name, "event_destroy")) return f_event_destroy_calls;
    if (!strcmp(name, "event_record")) return f_event_record_calls;
    if (!strcmp(name, "stream_wait_event")) return f_stream_wait_event_calls;
    if (!strcmp(name, "last_event_flags")) return f_last_event_flags;
    return -999;
}}
"#
        )
    }

    /// Read one fake counter by name.
    pub(crate) fn fake_get(rt: &HipRuntime, name: &str) -> i64 {
        unsafe {
            let f: Symbol<unsafe extern "C" fn(*const c_char) -> c_long> =
                rt.library().get(b"fake_get").unwrap();
            f(CString::new(name).unwrap().as_ptr())
        }
    }

    pub(crate) fn fake_reset(rt: &HipRuntime) {
        unsafe {
            let f: Symbol<unsafe extern "C" fn()> = rt.library().get(b"fake_reset").unwrap();
            f();
        }
    }

    fn fake_fail_sync(rt: &HipRuntime) {
        unsafe {
            let f: Symbol<unsafe extern "C" fn(c_int)> =
                rt.library().get(b"fake_set_device_sync_fail").unwrap();
            f(1);
        }
    }

    #[test]
    fn missing_library_error_path_lists_candidates() {
        let err = HipRuntime::load_from(&["libamdhip64_definitely_missing.so"])
            .err()
            .expect("missing library must fail");
        match err {
            HalError::LibraryLoad { lib, msg } => {
                assert_eq!(lib, "libamdhip64_definitely_missing.so");
                assert!(msg.contains("libamdhip64_definitely_missing.so"), "{msg}");
            }
            other => panic!("expected LibraryLoad, got {other:?}"),
        }
    }

    #[test]
    fn counters_enforce_zero_alloc_after_freeze() {
        let c = AllocationCounters::default();
        assert!(!c.is_frozen());
        c.record_malloc(1024).unwrap();
        c.record_malloc(2048).unwrap();
        assert_eq!(c.malloc_count(), 2);
        assert_eq!(c.live_bytes(), 3072);
        c.undo_malloc(2048);
        assert_eq!(c.malloc_count(), 1);
        assert_eq!(c.live_bytes(), 1024);
        c.record_free(1024);
        assert_eq!(c.free_count(), 1);
        assert_eq!(c.live_bytes(), 0);
        c.freeze();
        assert!(c.is_frozen());
        assert!(matches!(
            c.record_malloc(16),
            Err(HalError::SteadyStateAlloc { kind: "hipMalloc" })
        ));
        // Free stays legal after freeze (teardown is not a steady-state alloc).
        c.record_free(16);
        assert_eq!(c.free_count(), 2);
    }

    #[test]
    fn gfx1201_arch_parsing_and_cstr_field() {
        assert!(is_gfx1201_arch("gfx1201"));
        assert!(is_gfx1201_arch("gfx1201:sramecc+:xnack-"));
        assert!(is_gfx1201_arch("  GFX1201  "));
        assert!(!is_gfx1201_arch("gfx1151"));
        assert!(!is_gfx1201_arch("gfx1030:sramecc-:xnack+"));
        // cstr_field stops at the first NUL.
        let mut bytes: [c_char; 256] = [0; 256];
        for (d, s) in bytes.iter_mut().zip(b"gfx1201\0junk\0") {
            *d = *s as c_char;
        }
        assert_eq!(cstr_field(&bytes), "gfx1201");
        let props = HipDeviceProps::default();
        assert_eq!(props.gcn_arch_name(), "");
    }

    #[test]
    fn selector_picks_gfx1201_not_device_zero() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        let all = select_gfx1201_devices(&rt).unwrap();
        assert_eq!(all.len(), 1, "gfx1151 decoy must not match");
        assert_eq!(all[0].index, 1);
        assert_eq!(all[0].props.gcn_arch_name(), "gfx1201:sramecc+:xnack-");
        let dev = select_gfx1201_device(&rt).unwrap();
        assert_eq!(dev.index, 1);
        assert_eq!(fake_get(&rt, "set_device"), 1, "hipSetDevice(1), never 0");
    }

    #[test]
    fn fail_stop_guards_skip_release_after_fault() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        // Happy path: drops call hipFree / hipStreamDestroy / hipModuleUnload.
        fake_reset(&rt);
        {
            let _buf = VramBuffer::alloc(&rt, 4096).unwrap();
            let _stream = HipStreamGuard::create(&rt).unwrap();
            let _mod = HipModuleGuard::load(&rt, CStr::from_bytes_with_nul(b"f.hsaco\0").unwrap()).unwrap();
        }
        assert_eq!(fake_get(&rt, "free"), 1);
        assert_eq!(fake_get(&rt, "stream_destroy"), 1);
        assert_eq!(fake_get(&rt, "module_unload"), 1);

        // Fault path: mark_faulted -> every release call is skipped.
        fake_reset(&rt);
        {
            let mut buf = VramBuffer::alloc(&rt, 4096).unwrap();
            let mut stream = HipStreamGuard::create(&rt).unwrap();
            let mut module =
                HipModuleGuard::load(&rt, CStr::from_bytes_with_nul(b"f.hsaco\0").unwrap()).unwrap();
            buf.mark_faulted();
            stream.mark_faulted();
            module.mark_faulted();
            assert!(buf.faulted() && stream.faulted() && module.faulted());
        }
        assert_eq!(fake_get(&rt, "free"), 0);
        assert_eq!(fake_get(&rt, "stream_destroy"), 0);
        assert_eq!(fake_get(&rt, "module_unload"), 0);
    }

    #[test]
    fn pinned_host_guard_releases_on_drop_and_skips_after_fault() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        {
            let mut ph = PinnedHost::alloc(&rt, 4096).unwrap();
            assert_eq!(ph.bytes(), 4096);
            assert_eq!(ph.as_mut_bytes().len(), 4096);
        }
        assert_eq!(fake_get(&rt, "host_alloc"), 1);
        assert_eq!(fake_get(&rt, "host_free"), 1);
        fake_reset(&rt);
        {
            let mut ph = PinnedHost::alloc(&rt, 2048).unwrap();
            ph.mark_faulted();
            assert!(ph.faulted());
        }
        assert_eq!(fake_get(&rt, "host_alloc"), 1);
        assert_eq!(fake_get(&rt, "host_free"), 0);
    }

    #[test]
    fn device_sync_failure_marks_guards_fault_stop() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        fake_fail_sync(&rt);
        let mut buf = VramBuffer::alloc(&rt, 64).unwrap();
        let mut stream = HipStreamGuard::create(&rt).unwrap();
        let err = device_sync_or_fault_stop(&rt, &mut [&mut buf, &mut stream]);
        assert!(matches!(err, Err(HalError::Hip { op: "hipDeviceSynchronize", .. })));
        assert!(buf.faulted() && stream.faulted());
        drop(buf);
        drop(stream);
        assert_eq!(fake_get(&rt, "free"), 0);
        assert_eq!(fake_get(&rt, "stream_destroy"), 0);

        // Success path: no marks, drops release normally.
        fake_reset(&rt);
        let mut buf2 = VramBuffer::alloc(&rt, 64).unwrap();
        device_sync_or_fault_stop(&rt, &mut [&mut buf2]).unwrap();
        assert!(!buf2.faulted());
        drop(buf2);
        assert_eq!(fake_get(&rt, "free"), 1);
    }

    #[test]
    fn launch_kernel_routes_args_and_lds() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        let func = HipFunction {
            rt: rt.clone(),
            func: std::ptr::NonNull::dangling().as_ptr(),
            owner: std::ptr::null_mut(),
        };
        let mut args = KernelArgs::new();
        args.push(0x7F00_DEAD_BEEF_0000u64).push(4096u32);
        launch_kernel(&func, [2, 1, 1], [64, 1, 1], 1024, std::ptr::null_mut(), &mut args)
            .unwrap();
        assert_eq!(fake_get(&rt, "launch"), 1);
        assert_eq!(fake_get(&rt, "last_lds"), 1024);
    }

    // -- Wave 15 Slice A: HIP Graph capture/instantiate/launch/fail-stop ----

    #[test]
    fn hip_graph_capture_instantiate_launch_and_teardown() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        let stream = HipStreamGuard::create(&rt).unwrap();

        // Capture: begin -> recorded launches -> end. The fake shim counts
        // every capture entry point; the kernel launches inside the capture
        // window are recorded (not executed) by the real runtime.
        stream.begin_capture(HipStreamCaptureMode::ThreadLocal).unwrap();
        assert_eq!(fake_get(&rt, "begin_capture"), 1);
        let func = HipFunction {
            rt: rt.clone(),
            func: std::ptr::NonNull::dangling().as_ptr(),
            owner: std::ptr::null_mut(),
        };
        let mut args = KernelArgs::new();
        args.push(0x7F00_DEAD_BEEF_0000u64);
        launch_kernel(&func, [1, 1, 1], [32, 1, 1], 0, stream.handle(), &mut args).unwrap();
        let graph = stream.end_capture().unwrap();
        assert_eq!(fake_get(&rt, "end_capture"), 1);
        assert!(!graph.handle().is_null(), "end_capture must yield a graph handle");

        // Instantiate + replay: one launch replays the captured chain.
        let exec = graph.instantiate().unwrap();
        assert_eq!(fake_get(&rt, "instantiate"), 1);
        exec.launch(&stream).unwrap();
        assert_eq!(fake_get(&rt, "graph_launch"), 1, "one hipGraphLaunch replays the graph");

        // Happy-path teardown: both guards release their handles.
        drop(exec);
        drop(graph);
        drop(stream);
        assert_eq!(fake_get(&rt, "graph_exec_destroy"), 1);
        assert_eq!(fake_get(&rt, "graph_destroy"), 1);
    }

    #[test]
    fn hip_graph_guards_skip_teardown_after_fault() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        let stream = HipStreamGuard::create(&rt).unwrap();
        stream.begin_capture(HipStreamCaptureMode::Global).unwrap();
        let mut graph = stream.end_capture().unwrap();
        let mut exec = graph.instantiate().unwrap();
        // Fail-stop: a device fault marks both graph guards; their drops
        // then skip hipGraphDestroy / hipGraphExecDestroy.
        assert!(!graph.faulted() && !exec.faulted());
        graph.mark_faulted();
        exec.mark_faulted();
        assert!(graph.faulted() && exec.faulted());
        drop(exec);
        drop(graph);
        drop(stream);
        assert_eq!(fake_get(&rt, "graph_exec_destroy"), 0, "faulted exec skips destroy");
        assert_eq!(fake_get(&rt, "graph_destroy"), 0, "faulted graph skips destroy");
        // The capture mode enum mirrors the header values exactly.
        assert_eq!(HipStreamCaptureMode::Global as i32, 0);
        assert_eq!(HipStreamCaptureMode::ThreadLocal as i32, 1);
        assert_eq!(HipStreamCaptureMode::Relaxed as i32, 2);
    }

    #[test]
    fn hip_event_guard_record_wait_and_fail_stop() {
        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        assert!(rt.has_event_ops());
        {
            let s1 = HipStreamGuard::create(&rt).unwrap();
            let s2 = HipStreamGuard::create(&rt).unwrap();
            let ev = HipEventGuard::create_disable_timing(&rt).unwrap();
            assert_eq!(fake_get(&rt, "event_create"), 1);
            assert_eq!(fake_get(&rt, "last_event_flags"), HIP_EVENT_DISABLE_TIMING as i64);
            assert!(!ev.handle().is_null());
            ev.record(&s1).unwrap();
            s2.wait_event(&ev, 0).unwrap();
            assert_eq!(fake_get(&rt, "event_record"), 1);
            assert_eq!(fake_get(&rt, "stream_wait_event"), 1);
        }
        assert_eq!(fake_get(&rt, "event_destroy"), 1);

        // Fail-stop: faulted event skips hipEventDestroy.
        fake_reset(&rt);
        {
            let mut ev = HipEventGuard::create_disable_timing(&rt).unwrap();
            ev.mark_faulted();
            assert!(ev.faulted());
        }
        assert_eq!(fake_get(&rt, "event_create"), 1);
        assert_eq!(fake_get(&rt, "event_destroy"), 0);
    }

    #[test]
    fn host_register_and_unregister_route_args_and_flags() {
        assert_eq!(HIP_HOST_REGISTER_DEFAULT, 0x00);
        assert_eq!(HIP_HOST_REGISTER_PORTABLE, 0x01);
        assert_eq!(HIP_HOST_REGISTER_MAPPED, 0x02);
        assert_eq!(HIP_HOST_REGISTER_READ_ONLY, 0x08);

        let _guard = FAKE_SO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = fake_runtime();
        fake_reset(&rt);
        assert!(rt.has_host_register());

        let mut buf = vec![0u8; 4096];
        let flags = HIP_HOST_REGISTER_PORTABLE | HIP_HOST_REGISTER_READ_ONLY;
        unsafe {
            rt.host_register(buf.as_mut_ptr().cast(), buf.len(), flags).unwrap();
            rt.host_unregister(buf.as_mut_ptr().cast()).unwrap();
        }
        assert_eq!(fake_get(&rt, "host_register"), 1);
        assert_eq!(fake_get(&rt, "host_unregister"), 1);
        assert_eq!(fake_get(&rt, "last_host_register_bytes"), 4096);
        assert_eq!(fake_get(&rt, "last_host_register_flags"), flags as i64);
    }
}

