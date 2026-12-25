//! Module #5: Zero-Copy `PRIME DMA-BUF` XDNA 2 (`AIE2P`) Hippocampus NPU &
//! `VPE 6.1` (`ring vpe`) Hardware Vision Front-End HAL.
//!
//! Pure-Rust, zero-extra-dependency Linux DRM/ioctl + `libloading` driver layer:
//! - Talks directly to `/dev/accel/accel0` (`amdxdna 0.10.0`) via upstream Linux
//!   `DRM_IOCTL_AMDXDNA_*` ioctls (no XRT package required): queries live AIE2P
//!   array topology (`32` cores, `8` MemTiles, `8` Shim DMAs, `58 TOPS`), clocks,
//!   allocates `AMDXDNA_BO_SHMEM`, runs `SYNC_BO`, and exports/imports `PRIME DMA-BUF`.
//! - Drives Strix Halo's dedicated `VPE 6.1` fixed-function video engine via
//!   `libva.so.2` + `libva-drm.so.2` (`VAEntrypointVideoProc`) at `0%` GPU shader
//!   steal and exports live output surfaces via `vaExportSurfaceHandle(DRM_PRIME_2)`
//!   for zero-copy import into both `/dev/accel/accel0` (`XDNA 2`) and `R9700`
//!   (`libdrm_amdgpu.so.1` `amdgpu_bo_import` + `AMDGPU_VA_OP_MAP`).
//!
//! Opt-in via `FERRITE_XDNA2_HIPPOCAMPUS=1` and `FERRITE_VPE61_VISION=1`
//! (both default `false` — `0 B` overhead when disabled).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs;
use std::os::fd::RawFd;
use std::path::Path;
use std::time::Instant;

use libloading::Library;

use crate::HalError;

/// Read `FERRITE_XDNA2_HIPPOCAMPUS` opt-in flag (default `false`).
pub fn xdna2_hippocampus_enabled_from_env() -> bool {
    std::env::var("FERRITE_XDNA2_HIPPOCAMPUS")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// Read `FERRITE_VPE61_VISION` opt-in flag (default `false`).
pub fn vpe61_vision_enabled_from_env() -> bool {
    std::env::var("FERRITE_VPE61_VISION")
        .ok()
        .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Linux DRM / AMDXDNA UAPI ioctl constants & ABI-pinned structs
// ---------------------------------------------------------------------------

const IOC_WRITE: libc::c_ulong = 1;
const IOC_READ: libc::c_ulong = 2;
const DRM_IOCTL_BASE: libc::c_ulong = b'd' as libc::c_ulong;
const DRM_COMMAND_BASE: libc::c_ulong = 0x40;

const fn drm_iow(nr: libc::c_ulong, size: usize) -> libc::c_ulong {
    (IOC_WRITE << 30) | ((size as libc::c_ulong) << 16) | (DRM_IOCTL_BASE << 8) | nr
}

const fn drm_iowr(nr: libc::c_ulong, size: usize) -> libc::c_ulong {
    ((IOC_READ | IOC_WRITE) << 30) | ((size as libc::c_ulong) << 16) | (DRM_IOCTL_BASE << 8) | nr
}

pub const DRM_CLOEXEC: u32 = libc::O_CLOEXEC as u32;
pub const DRM_RDWR: u32 = libc::O_RDWR as u32;

pub const AMDXDNA_BO_SHMEM: u32 = 1;
pub const SYNC_DIRECT_TO_DEVICE: u32 = 0;
pub const SYNC_DIRECT_FROM_DEVICE: u32 = 1;

const DRM_AMDXDNA_QUERY_AIE_METADATA: u32 = 1;
const DRM_AMDXDNA_QUERY_CLOCK_METADATA: u32 = 3;
const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = 8;
const DRM_AMDXDNA_QUERY_RESOURCE_INFO: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct DrmGemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct DrmPrimeHandle {
    handle: u32,
    flags: u32,
    fd: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaCreateBo {
    flags: u64,
    vaddr: u64,
    size: u64,
    bo_type: u32,
    handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaGetBoInfo {
    ext: u64,
    ext_flags: u64,
    handle: u32,
    pad: u32,
    map_offset: u64,
    vaddr: u64,
    xdna_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaSyncBo {
    handle: u32,
    direction: u32,
    offset: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaGetInfo {
    param: u32,
    buffer_size: u32,
    buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryFwVersion {
    major: u32,
    minor: u32,
    patch: u32,
    build: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryAieVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryAieTileMeta {
    row_count: u16,
    row_start: u16,
    dma_channel_count: u16,
    lock_count: u16,
    event_reg_count: u16,
    pad: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryAieMetadata {
    col_size: u32,
    cols: u16,
    rows: u16,
    version: AmdxdnaQueryAieVersion,
    core: AmdxdnaQueryAieTileMeta,
    mem: AmdxdnaQueryAieTileMeta,
    shim: AmdxdnaQueryAieTileMeta,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryClock {
    name: [u8; 16],
    freq_mhz: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaQueryClockMetadata {
    mp_npu_clock: AmdxdnaQueryClock,
    h_clock: AmdxdnaQueryClock,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdxdnaResourceInfo {
    npu_clk_max: u64,
    npu_tops_max: u64,
    npu_task_max: u64,
    npu_tops_curr: u64,
    npu_task_curr: u64,
}

const DRM_IOCTL_GEM_CLOSE: libc::c_ulong = drm_iow(0x09, std::mem::size_of::<DrmGemClose>());
const DRM_IOCTL_PRIME_HANDLE_TO_FD: libc::c_ulong =
    drm_iowr(0x2d, std::mem::size_of::<DrmPrimeHandle>());
const DRM_IOCTL_PRIME_FD_TO_HANDLE: libc::c_ulong =
    drm_iowr(0x2e, std::mem::size_of::<DrmPrimeHandle>());
const DRM_IOCTL_AMDXDNA_CREATE_BO: libc::c_ulong =
    drm_iowr(DRM_COMMAND_BASE + 3, std::mem::size_of::<AmdxdnaCreateBo>());
const DRM_IOCTL_AMDXDNA_GET_BO_INFO: libc::c_ulong =
    drm_iowr(DRM_COMMAND_BASE + 4, std::mem::size_of::<AmdxdnaGetBoInfo>());
const DRM_IOCTL_AMDXDNA_SYNC_BO: libc::c_ulong =
    drm_iowr(DRM_COMMAND_BASE + 5, std::mem::size_of::<AmdxdnaSyncBo>());
const DRM_IOCTL_AMDXDNA_GET_INFO: libc::c_ulong =
    drm_iowr(DRM_COMMAND_BASE + 7, std::mem::size_of::<AmdxdnaGetInfo>());

const _: () = {
    use std::mem::size_of;
    assert!(size_of::<DrmGemClose>() == 8);
    assert!(size_of::<DrmPrimeHandle>() == 12);
    assert!(size_of::<AmdxdnaCreateBo>() == 32);
    assert!(size_of::<AmdxdnaGetBoInfo>() == 48);
    assert!(size_of::<AmdxdnaSyncBo>() == 24);
    assert!(size_of::<AmdxdnaGetInfo>() == 16);
    assert!(size_of::<AmdxdnaQueryAieMetadata>() == 64);
    assert!(size_of::<AmdxdnaResourceInfo>() == 40);
};

/// Live silicon telemetry queried directly from `/dev/accel/accel0` firmware.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Xdna2Telemetry {
    pub fw_version: (u32, u32, u32, u32),
    pub aie_version: (u32, u32),
    pub cols: u16,
    pub rows: u16,
    pub core_tiles: u32,
    pub mem_tiles: u32,
    pub shim_tiles: u32,
    pub mp_npu_mhz: u32,
    pub h_clock_mhz: u32,
    pub max_tops: u64,
    pub max_tasks: u64,
    pub active_tasks: u64,
}

/// RAII owner for an exported Linux `PRIME DMA-BUF` file descriptor.
/// Automatically closes the fd on drop so early `?` error paths never leak fds.
pub struct OwnedDmabufFd {
    fd: RawFd,
}

impl OwnedDmabufFd {
    /// Wrap a raw non-negative fd into an RAII guard.
    ///
    /// # Safety
    /// Caller transfers sole ownership of `fd`.
    pub unsafe fn from_raw_fd(fd: RawFd) -> Self {
        Self { fd }
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.fd
    }
}

impl Drop for OwnedDmabufFd {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
        }
    }
}

/// RAII handle to `/dev/accel/accel0` (`amdxdna`).
pub struct Xdna2Device {
    fd: RawFd,
}

unsafe fn ioctl_retry_eintr<T>(fd: RawFd, req: libc::c_ulong, arg: *mut T) -> c_int {
    loop {
        let rc = unsafe { libc::ioctl(fd, req, arg) };
        if rc == 0 {
            return 0;
        }
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return rc;
    }
}

impl Xdna2Device {
    pub fn open_default() -> Result<Self, HalError> {
        Self::open_path("/dev/accel/accel0")
    }

    pub fn open_path(path: &str) -> Result<Self, HalError> {
        let cpath = CString::new(path).map_err(|_| HalError::InvalidInput {
            op: "Xdna2Device::open_path",
            msg: "interior NUL in device path".into(),
        })?;
        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(HalError::InvalidInput {
                op: "open(/dev/accel/accel0)",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(Self { fd })
    }

    pub fn fd(&self) -> RawFd {
        self.fd
    }

    fn get_info<T: Default>(&self, param: u32) -> Result<T, HalError> {
        let mut out = T::default();
        let mut req = AmdxdnaGetInfo {
            param,
            buffer_size: std::mem::size_of::<T>() as u32,
            buffer: std::ptr::addr_of_mut!(out) as u64,
        };
        let rc = unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_AMDXDNA_GET_INFO, &mut req) };
        if rc != 0 {
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_AMDXDNA_GET_INFO",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(out)
    }

    pub fn query_telemetry(&self) -> Result<Xdna2Telemetry, HalError> {
        let fw: AmdxdnaQueryFwVersion = self.get_info(DRM_AMDXDNA_QUERY_FIRMWARE_VERSION)?;
        let meta: AmdxdnaQueryAieMetadata = self.get_info(DRM_AMDXDNA_QUERY_AIE_METADATA)?;
        let clk: AmdxdnaQueryClockMetadata = self.get_info(DRM_AMDXDNA_QUERY_CLOCK_METADATA)?;
        let res: AmdxdnaResourceInfo = self.get_info(DRM_AMDXDNA_QUERY_RESOURCE_INFO)?;
        Ok(Xdna2Telemetry {
            fw_version: (fw.major, fw.minor, fw.patch, fw.build),
            aie_version: (meta.version.major, meta.version.minor),
            cols: meta.cols,
            rows: meta.rows,
            core_tiles: (meta.cols as u32) * (meta.core.row_count as u32),
            mem_tiles: (meta.cols as u32) * (meta.mem.row_count as u32),
            shim_tiles: (meta.cols as u32) * (meta.shim.row_count as u32),
            mp_npu_mhz: clk.mp_npu_clock.freq_mhz,
            h_clock_mhz: clk.h_clock.freq_mhz,
            max_tops: res.npu_tops_max,
            max_tasks: res.npu_task_max,
            active_tasks: res.npu_task_curr,
        })
    }

    /// Allocate a host-coherent `AMDXDNA_BO_SHMEM` buffer on XDNA 2 and mmap it.
    pub fn alloc_shmem_bo(&self, size: usize) -> Result<Xdna2ShmemBo<'_>, HalError> {
        if size == 0 {
            return Err(HalError::InvalidInput {
                op: "Xdna2Device::alloc_shmem_bo",
                msg: "buffer size must be > 0".into(),
            });
        }
        let mut req = AmdxdnaCreateBo {
            flags: 0,
            vaddr: 0,
            size: size as u64,
            bo_type: AMDXDNA_BO_SHMEM,
            handle: 0,
        };
        if unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &mut req) } != 0 {
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_AMDXDNA_CREATE_BO",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        let mut bi = AmdxdnaGetBoInfo {
            handle: req.handle,
            ..Default::default()
        };
        if unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &mut bi) } != 0 {
            let mut cl = DrmGemClose {
                handle: req.handle,
                pad: 0,
            };
            unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_GEM_CLOSE, &mut cl) };
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_AMDXDNA_GET_BO_INFO",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.fd,
                bi.map_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            let mut cl = DrmGemClose {
                handle: req.handle,
                pad: 0,
            };
            unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_GEM_CLOSE, &mut cl) };
            return Err(HalError::InvalidInput {
                op: "mmap(AMDXDNA_BO_SHMEM)",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(Xdna2ShmemBo {
            dev: self,
            handle: req.handle,
            size,
            map_offset: bi.map_offset,
            ptr,
        })
    }

    pub fn export_prime_fd(&self, handle: u32) -> Result<OwnedDmabufFd, HalError> {
        let mut ph = DrmPrimeHandle {
            handle,
            flags: DRM_CLOEXEC | DRM_RDWR,
            fd: -1,
        };
        if unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &mut ph) } != 0
            || ph.fd < 0
        {
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_PRIME_HANDLE_TO_FD(xdna2)",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(unsafe { OwnedDmabufFd::from_raw_fd(ph.fd) })
    }

    pub fn import_prime_fd(&self, dmabuf_fd: RawFd) -> Result<u32, HalError> {
        if dmabuf_fd < 0 {
            return Err(HalError::InvalidInput {
                op: "Xdna2Device::import_prime_fd",
                msg: format!("invalid negative dmabuf fd {dmabuf_fd}"),
            });
        }
        let mut ph = DrmPrimeHandle {
            handle: 0,
            flags: 0,
            fd: dmabuf_fd,
        };
        if unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &mut ph) } != 0 {
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_PRIME_FD_TO_HANDLE(xdna2)",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(ph.handle)
    }

    pub fn close_handle(&self, handle: u32) {
        let mut cl = DrmGemClose { handle, pad: 0 };
        unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_GEM_CLOSE, &mut cl) };
    }

    pub fn sync_bo(&self, handle: u32, direction: u32, size: usize) -> Result<(), HalError> {
        if size == 0 {
            return Err(HalError::InvalidInput {
                op: "Xdna2Device::sync_bo",
                msg: "sync size must be > 0".into(),
            });
        }
        let mut sb = AmdxdnaSyncBo {
            handle,
            direction,
            offset: 0,
            size: size as u64,
        };
        if unsafe { ioctl_retry_eintr(self.fd, DRM_IOCTL_AMDXDNA_SYNC_BO, &mut sb) } != 0 {
            return Err(HalError::InvalidInput {
                op: "DRM_IOCTL_AMDXDNA_SYNC_BO",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(())
    }
}

impl Drop for Xdna2Device {
    fn drop(&mut self) {
        unsafe { libc::close(self.fd) };
    }
}

/// RAII mapped `AMDXDNA_BO_SHMEM` buffer.
pub struct Xdna2ShmemBo<'a> {
    dev: &'a Xdna2Device,
    handle: u32,
    size: usize,
    map_offset: u64,
    ptr: *mut c_void,
}

impl<'a> Xdna2ShmemBo<'a> {
    pub fn handle(&self) -> u32 {
        self.handle
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn map_offset(&self) -> u64 {
        self.map_offset
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.size) }
    }
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.size) }
    }
}

impl Drop for Xdna2ShmemBo<'_> {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr, self.size) };
        self.dev.close_handle(self.handle);
    }
}

// ---------------------------------------------------------------------------
// DRM render-node discovery + libdrm_amdgpu zero-copy PRIME GPUVM importer
// ---------------------------------------------------------------------------

/// Validate a VPE source/output ROI against a surface of `max_w` x `max_h`
/// pixels: non-negative origin, positive extent, fully inside the surface.
pub fn validate_vpe_roi(roi: VaRect, max_w: u32, max_h: u32) -> Result<(), HalError> {
    let ok = roi.x >= 0
        && roi.y >= 0
        && roi.width > 0
        && roi.height > 0
        && (roi.x as u32 + roi.width as u32) <= max_w
        && (roi.y as u32 + roi.height as u32) <= max_h;
    if !ok {
        return Err(HalError::InvalidInput {
            op: "validate_vpe_roi",
            msg: format!(
                "roi x={} y={} w={} h={} outside {max_w}x{max_h} surface",
                roi.x, roi.y, roi.width, roi.height
            ),
        });
    }
    Ok(())
}

/// Clamp `(x, y, w, h)` into a `max_w` x `max_h` surface and build a valid
/// `VaRect` (positive extent, always inside bounds).
fn clamp_vpe_roi(x: u32, y: u32, w: u32, h: u32, max_w: u32, max_h: u32) -> VaRect {
    let x = x.min(max_w.saturating_sub(1)).min(i16::MAX as u32);
    let y = y.min(max_h.saturating_sub(1)).min(i16::MAX as u32);
    let width = w.min(max_w - x).max(1);
    let height = h.min(max_h - y).max(1);
    VaRect {
        x: x as i16,
        y: y as i16,
        width: width as u16,
        height: height as u16,
    }
}

/// Discover the `/dev/dri/renderD*` path matching a PCI device ID (`0x1586` = 8060S, `0x7551` = R9700).
pub fn find_render_node_by_pci_id(pci_id_hex: &str) -> Option<(String, Option<String>)> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for ent in entries.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if !name.starts_with("renderD") {
            continue;
        }
        let dev_dir = ent.path().join("device");
        let Ok(did) = fs::read_to_string(dev_dir.join("device")) else {
            continue;
        };
        if did.trim().eq_ignore_ascii_case(pci_id_hex) {
            let busy_path = dev_dir.join("gpu_busy_percent");
            let busy = busy_path.exists().then(|| busy_path.to_string_lossy().into_owned());
            return Some((format!("/dev/dri/{name}"), busy));
        }
    }
    None
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct AmdgpuBoImportResult {
    buf_handle: *mut c_void,
    alloc_size: u64,
}

type FnAmdgpuDevInit = unsafe extern "C" fn(c_int, *mut u32, *mut u32, *mut *mut c_void) -> c_int;
type FnAmdgpuDevDeinit = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnAmdgpuBoImport =
    unsafe extern "C" fn(*mut c_void, u32, u32, *mut AmdgpuBoImportResult) -> c_int;
type FnAmdgpuBoFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnAmdgpuVaAlloc =
    unsafe extern "C" fn(*mut c_void, u32, u64, u64, u64, *mut u64, *mut *mut c_void, u64) -> c_int;
type FnAmdgpuVaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnAmdgpuBoVaOp = unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64, u32) -> c_int;

const AMDGPU_BO_HANDLE_TYPE_DMA_BUF_FD: u32 = 2;
const AMDGPU_GPU_VA_RANGE_GENERAL: u32 = 0;
const AMDGPU_VA_OP_MAP: u32 = 1;
const AMDGPU_VA_OP_UNMAP: u32 = 2;

/// Zero-copy `PRIME DMA-BUF` GPUVM importer via dynamically loaded `libdrm_amdgpu.so.1`.
pub struct AmdgpuPrimeDevice {
    _lib: Library,
    fd: RawFd,
    dev: *mut c_void,
    f_deinit: FnAmdgpuDevDeinit,
    f_bo_import: FnAmdgpuBoImport,
    f_bo_free: FnAmdgpuBoFree,
    f_va_alloc: FnAmdgpuVaAlloc,
    f_va_free: FnAmdgpuVaFree,
    f_bo_va_op: FnAmdgpuBoVaOp,
}

impl AmdgpuPrimeDevice {
    pub fn open(render_path: &str) -> Result<Self, HalError> {
        let lib = unsafe { Library::new("libdrm_amdgpu.so.1") }.map_err(|e| {
            HalError::LibraryLoad {
                lib: "libdrm_amdgpu.so.1",
                msg: e.to_string(),
            }
        })?;
        let cpath = CString::new(render_path).map_err(|_| HalError::InvalidInput {
            op: "AmdgpuPrimeDevice::open",
            msg: "invalid path".into(),
        })?;
        unsafe {
            let f_init: FnAmdgpuDevInit = *lib
                .get(b"amdgpu_device_initialize\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_deinit: FnAmdgpuDevDeinit = *lib
                .get(b"amdgpu_device_deinitialize\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_bo_import: FnAmdgpuBoImport = *lib
                .get(b"amdgpu_bo_import\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_bo_free: FnAmdgpuBoFree = *lib
                .get(b"amdgpu_bo_free\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_va_alloc: FnAmdgpuVaAlloc = *lib
                .get(b"amdgpu_va_range_alloc\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_va_free: FnAmdgpuVaFree = *lib
                .get(b"amdgpu_va_range_free\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;
            let f_bo_va_op: FnAmdgpuBoVaOp = *lib
                .get(b"amdgpu_bo_va_op\0")
                .map_err(|e| HalError::LibraryLoad {
                    lib: "libdrm_amdgpu.so.1",
                    msg: e.to_string(),
                })?;

            let fd = libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            if fd < 0 {
                return Err(HalError::InvalidInput {
                    op: "open(renderD*)",
                    msg: std::io::Error::last_os_error().to_string(),
                });
            }

            let (mut maj, mut min) = (0u32, 0u32);
            let mut dev: *mut c_void = std::ptr::null_mut();
            if f_init(fd, &mut maj, &mut min, &mut dev) != 0 || dev.is_null() {
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "amdgpu_device_initialize",
                    msg: "failed to initialize amdgpu DRM device".into(),
                });
            }
            Ok(Self {
                _lib: lib,
                fd,
                dev,
                f_deinit,
                f_bo_import,
                f_bo_free,
                f_va_alloc,
                f_va_free,
                f_bo_va_op,
            })
        }
    }

    /// Import a Linux `PRIME DMA-BUF` fd zero-copy and bind a live GPUVM virtual address.
    /// Returns `(alloc_size_bytes, gpuvm_va)` and cleanly unmaps/releases afterwards.
    pub fn verify_zero_copy_prime_import(&self, dmabuf_fd: RawFd) -> Result<(u64, u64), HalError> {
        if dmabuf_fd < 0 {
            return Err(HalError::InvalidInput {
                op: "AmdgpuPrimeDevice::verify_zero_copy_prime_import",
                msg: format!("invalid negative dmabuf fd {dmabuf_fd}"),
            });
        }
        let mut imp = AmdgpuBoImportResult::default();
        let rc = unsafe {
            (self.f_bo_import)(
                self.dev,
                AMDGPU_BO_HANDLE_TYPE_DMA_BUF_FD,
                dmabuf_fd as u32,
                &mut imp,
            )
        };
        if rc != 0 || imp.buf_handle.is_null() {
            return Err(HalError::InvalidInput {
                op: "amdgpu_bo_import(DMA_BUF_FD)",
                msg: format!("returned {rc}"),
            });
        }
        let mut va = 0u64;
        let mut va_handle: *mut c_void = std::ptr::null_mut();
        let r_va = unsafe {
            (self.f_va_alloc)(
                self.dev,
                AMDGPU_GPU_VA_RANGE_GENERAL,
                imp.alloc_size,
                4096,
                0,
                &mut va,
                &mut va_handle,
                0,
            )
        };
        let r_map = if r_va == 0 {
            unsafe { (self.f_bo_va_op)(imp.buf_handle, 0, imp.alloc_size, va, 0, AMDGPU_VA_OP_MAP) }
        } else {
            -1
        };
        if r_map == 0 {
            unsafe { (self.f_bo_va_op)(imp.buf_handle, 0, imp.alloc_size, va, 0, AMDGPU_VA_OP_UNMAP) };
        }
        if !va_handle.is_null() {
            unsafe { (self.f_va_free)(va_handle) };
        }
        unsafe { (self.f_bo_free)(imp.buf_handle) };
        if r_va != 0 || r_map != 0 {
            return Err(HalError::InvalidInput {
                op: "amdgpu_bo_va_op(MAP)",
                msg: format!("r_va={r_va}, r_map={r_map}"),
            });
        }
        Ok((imp.alloc_size, va))
    }
}

impl Drop for AmdgpuPrimeDevice {
    fn drop(&mut self) {
        unsafe {
            (self.f_deinit)(self.dev);
            libc::close(self.fd);
        }
    }
}

// ---------------------------------------------------------------------------
// VA-API 1.x/2.x VPE 6.1 Hardware Vision Front-End (dynamic libva.so.2 + libva-drm.so.2)
// ---------------------------------------------------------------------------

type VaDisplay = *mut c_void;
type VaStatus = c_int;
type VaConfigId = u32;
type VaContextId = u32;
type VaSurfaceId = u32;
type VaBufferId = u32;
type VaImageId = u32;

const VA_STATUS_SUCCESS: VaStatus = 0;
const VA_PROFILE_NONE: c_int = -1;
const VA_ENTRYPOINT_VIDEO_PROC: c_int = 10;
const VA_RT_FORMAT_YUV420: u32 = 0x0000_0001;
const VA_RT_FORMAT_RGB32: u32 = 0x0002_0000;
const VA_FOURCC_NV12: i32 = 0x3231_564E;
const VA_FOURCC_RGBA: i32 = 0x4142_4752;
const VA_PROGRESSIVE: c_int = 1;
const VA_PROC_PIPELINE_PARAM_BUF_TYPE: c_int = 41;
const VA_SURFACE_ATTRIB_PIXEL_FORMAT: u32 = 1;
const VA_SURFACE_ATTRIB_SETTABLE: u32 = 2;
const VA_GENERIC_VALUE_TYPE_INT: u32 = 1;
const VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2: u32 = 0x4000_0000;
const VA_EXPORT_SURFACE_READ_ONLY: u32 = 0x0001;
const VA_EXPORT_SURFACE_COMPOSED_LAYERS: u32 = 0x0008;

#[repr(C)]
#[derive(Clone, Copy)]
struct VaGenericValue {
    val_type: u32,
    _pad: u32,
    int_val: i32,
    _tail: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VaSurfaceAttrib {
    attr_type: u32,
    flags: u32,
    value: VaGenericValue,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VaRect {
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VaProcPipelineParamBuf {
    surface: VaSurfaceId,
    _pad0: u32,
    surface_region: *const VaRect,
    surface_color_standard: u32,
    _pad1: u32,
    output_region: *const VaRect,
    output_background_color: u32,
    output_color_standard: u32,
    pipeline_flags: u32,
    filter_flags: u32,
    tail_zeros: [u8; 464],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct VaDrmPrimeObject {
    fd: c_int,
    size: u32,
    drm_format_modifier: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct VaDrmPrimeLayer {
    drm_format: u32,
    num_planes: u32,
    object_index: [u32; 4],
    offset: [u32; 4],
    pitch: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct VaDrmPrimeSurfaceDesc {
    fourcc: u32,
    width: u32,
    height: u32,
    num_objects: u32,
    objects: [VaDrmPrimeObject; 4],
    num_layers: u32,
    layers: [VaDrmPrimeLayer; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VaImageFormat {
    fourcc: u32,
    byte_order: u32,
    bits_per_pixel: u32,
    depth: u32,
    red_mask: u32,
    green_mask: u32,
    blue_mask: u32,
    alpha_mask: u32,
    va_reserved: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VaImage {
    image_id: VaImageId,
    format: VaImageFormat,
    buf: VaBufferId,
    width: u16,
    height: u16,
    data_size: u32,
    num_planes: u32,
    pitches: [u32; 3],
    offsets: [u32; 3],
    num_palette_entries: i32,
    entry_bytes: i32,
    component_order: [i8; 4],
    va_reserved: [u32; 4],
}

const _: () = {
    use std::mem::size_of;
    assert!(size_of::<VaSurfaceAttrib>() == 24);
    assert!(size_of::<VaProcPipelineParamBuf>() == 512);
    assert!(size_of::<VaDrmPrimeObject>() == 16);
};

type FnVaGetDisplayDrm = unsafe extern "C" fn(c_int) -> VaDisplay;
type FnVaInitialize = unsafe extern "C" fn(VaDisplay, *mut c_int, *mut c_int) -> VaStatus;
type FnVaTerminate = unsafe extern "C" fn(VaDisplay) -> VaStatus;
type FnVaQueryVendor = unsafe extern "C" fn(VaDisplay) -> *const c_char;
type FnVaCreateConfig =
    unsafe extern "C" fn(VaDisplay, c_int, c_int, *mut c_void, c_int, *mut VaConfigId) -> VaStatus;
type FnVaDestroyConfig = unsafe extern "C" fn(VaDisplay, VaConfigId) -> VaStatus;
type FnVaCreateSurfaces = unsafe extern "C" fn(
    VaDisplay,
    c_uint,
    c_uint,
    c_uint,
    *mut VaSurfaceId,
    c_uint,
    *mut VaSurfaceAttrib,
    c_uint,
) -> VaStatus;
type FnVaDestroySurfaces = unsafe extern "C" fn(VaDisplay, *mut VaSurfaceId, c_int) -> VaStatus;
type FnVaCreateContext = unsafe extern "C" fn(
    VaDisplay,
    VaConfigId,
    c_int,
    c_int,
    c_int,
    *mut VaSurfaceId,
    c_int,
    *mut VaContextId,
) -> VaStatus;
type FnVaDestroyContext = unsafe extern "C" fn(VaDisplay, VaContextId) -> VaStatus;
type FnVaCreateBuffer = unsafe extern "C" fn(
    VaDisplay,
    VaContextId,
    c_int,
    c_uint,
    c_uint,
    *mut c_void,
    *mut VaBufferId,
) -> VaStatus;
type FnVaDestroyBuffer = unsafe extern "C" fn(VaDisplay, VaBufferId) -> VaStatus;
type FnVaBeginPicture = unsafe extern "C" fn(VaDisplay, VaContextId, VaSurfaceId) -> VaStatus;
type FnVaRenderPicture = unsafe extern "C" fn(VaDisplay, VaContextId, *mut VaBufferId, c_int) -> VaStatus;
type FnVaEndPicture = unsafe extern "C" fn(VaDisplay, VaContextId) -> VaStatus;
type FnVaSyncSurface = unsafe extern "C" fn(VaDisplay, VaSurfaceId) -> VaStatus;
type FnVaDeriveImage = unsafe extern "C" fn(VaDisplay, VaSurfaceId, *mut VaImage) -> VaStatus;
type FnVaDestroyImage = unsafe extern "C" fn(VaDisplay, VaImageId) -> VaStatus;
type FnVaMapBuffer = unsafe extern "C" fn(VaDisplay, VaBufferId, *mut *mut c_void) -> VaStatus;
type FnVaUnmapBuffer = unsafe extern "C" fn(VaDisplay, VaBufferId) -> VaStatus;
type FnVaExportSurfaceHandle =
    unsafe extern "C" fn(VaDisplay, VaSurfaceId, u32, u32, *mut c_void) -> VaStatus;

/// Live exported `VPE 6.1` `DRM_PRIME_2` `DMA-BUF` handle (closes fd on drop).
pub struct VpeExportedPrime {
    pub fd: RawFd,
    pub size_bytes: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub modifier: u64,
}

impl Drop for VpeExportedPrime {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
        }
    }
}

/// Measured throughput & zero-CU-steal report from `Vpe61VisionEngine::benchmark_vpe`.
#[derive(Clone, Debug)]
pub struct Vpe61BenchResult {
    pub vendor: String,
    pub sync_ms_per_frame: f64,
    pub sync_cpu_ms_per_frame: f64,
    pub pipe_ms_per_frame: f64,
    pub pipe_cpu_ms_per_frame: f64,
    pub gpu_busy_avg_pct: Option<f64>,
    pub gpu_busy_max_pct: Option<i32>,
}

fn process_cpu_ms() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    (ts.tv_sec as f64) * 1e3 + (ts.tv_nsec as f64) * 1e-6
}

fn read_busy_pct(path: Option<&str>) -> Option<i32> {
    let p = path?;
    fs::read_to_string(Path::new(p)).ok()?.trim().parse().ok()
}

/// Hardware `VPE 6.1` fixed-function vision front-end (`4K NV12` -> ROI crop+scale+CSC -> RGBA).
pub struct Vpe61VisionEngine {
    _libva: Library,
    _libva_drm: Library,
    fd: RawFd,
    dpy: VaDisplay,
    cfg: VaConfigId,
    ctx: VaContextId,
    src_surf: VaSurfaceId,
    dst_surf: VaSurfaceId,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    vendor: String,
    f_terminate: FnVaTerminate,
    f_destroy_cfg: FnVaDestroyConfig,
    f_create_surfs: FnVaCreateSurfaces,
    f_destroy_surfs: FnVaDestroySurfaces,
    f_destroy_ctx: FnVaDestroyContext,
    f_create_buf: FnVaCreateBuffer,
    f_destroy_buf: FnVaDestroyBuffer,
    f_begin: FnVaBeginPicture,
    f_render: FnVaRenderPicture,
    f_end: FnVaEndPicture,
    f_sync: FnVaSyncSurface,
    f_derive_img: FnVaDeriveImage,
    f_destroy_img: FnVaDestroyImage,
    f_map_buf: FnVaMapBuffer,
    f_unmap_buf: FnVaUnmapBuffer,
    f_export: FnVaExportSurfaceHandle,
}

impl Vpe61VisionEngine {
    pub fn open(render_path: &str, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<Self, HalError> {
        if src_w == 0
            || src_h == 0
            || dst_w == 0
            || dst_h == 0
            || src_w > u16::MAX as u32
            || src_h > u16::MAX as u32
            || dst_w > u16::MAX as u32
            || dst_h > u16::MAX as u32
            || !src_w.is_multiple_of(2)
            || !src_h.is_multiple_of(2)
        {
            return Err(HalError::InvalidInput {
                op: "Vpe61VisionEngine::open",
                msg: format!(
                    "invalid VPE dimensions src={src_w}x{src_h} dst={dst_w}x{dst_h} (require 1..=65535 and even NV12 src)"
                ),
            });
        }
        let libva = unsafe { Library::new("libva.so.2") }.map_err(|e| HalError::LibraryLoad {
            lib: "libva.so.2",
            msg: e.to_string(),
        })?;
        let libva_drm =
            unsafe { Library::new("libva-drm.so.2") }.map_err(|e| HalError::LibraryLoad {
                lib: "libva-drm.so.2",
                msg: e.to_string(),
            })?;
        let cpath = CString::new(render_path).map_err(|_| HalError::InvalidInput {
            op: "Vpe61VisionEngine::open",
            msg: "invalid path".into(),
        })?;

        macro_rules! sym {
            ($lib:expr, $ty:ty, $name:literal) => {{
                let s = unsafe { $lib.get::<$ty>($name) }.map_err(|e| HalError::LibraryLoad {
                    lib: "libva",
                    msg: e.to_string(),
                })?;
                *s
            }};
        }

        let f_get_dpy = sym!(libva_drm, FnVaGetDisplayDrm, b"vaGetDisplayDRM\0");
        let f_init = sym!(libva, FnVaInitialize, b"vaInitialize\0");
        let f_terminate = sym!(libva, FnVaTerminate, b"vaTerminate\0");
        let f_vendor = sym!(libva, FnVaQueryVendor, b"vaQueryVendorString\0");
        let f_create_cfg = sym!(libva, FnVaCreateConfig, b"vaCreateConfig\0");
        let f_destroy_cfg = sym!(libva, FnVaDestroyConfig, b"vaDestroyConfig\0");
        let f_create_surfs = sym!(libva, FnVaCreateSurfaces, b"vaCreateSurfaces\0");
        let f_destroy_surfs = sym!(libva, FnVaDestroySurfaces, b"vaDestroySurfaces\0");
        let f_create_ctx = sym!(libva, FnVaCreateContext, b"vaCreateContext\0");
        let f_destroy_ctx = sym!(libva, FnVaDestroyContext, b"vaDestroyContext\0");
        let f_create_buf = sym!(libva, FnVaCreateBuffer, b"vaCreateBuffer\0");
        let f_destroy_buf = sym!(libva, FnVaDestroyBuffer, b"vaDestroyBuffer\0");
        let f_begin = sym!(libva, FnVaBeginPicture, b"vaBeginPicture\0");
        let f_render = sym!(libva, FnVaRenderPicture, b"vaRenderPicture\0");
        let f_end = sym!(libva, FnVaEndPicture, b"vaEndPicture\0");
        let f_sync = sym!(libva, FnVaSyncSurface, b"vaSyncSurface\0");
        let f_derive_img = sym!(libva, FnVaDeriveImage, b"vaDeriveImage\0");
        let f_destroy_img = sym!(libva, FnVaDestroyImage, b"vaDestroyImage\0");
        let f_map_buf = sym!(libva, FnVaMapBuffer, b"vaMapBuffer\0");
        let f_unmap_buf = sym!(libva, FnVaUnmapBuffer, b"vaUnmapBuffer\0");
        let f_export = sym!(libva, FnVaExportSurfaceHandle, b"vaExportSurfaceHandle\0");

        let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            return Err(HalError::InvalidInput {
                op: "open(VPE render node)",
                msg: std::io::Error::last_os_error().to_string(),
            });
        }

        unsafe {
            let dpy = f_get_dpy(fd);
            let (mut maj, mut min) = (0, 0);
            if dpy.is_null() || f_init(dpy, &mut maj, &mut min) != VA_STATUS_SUCCESS {
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "vaInitialize",
                    msg: "VA-API init failed on render node".into(),
                });
            }
            let vptr = f_vendor(dpy);
            let vendor = if vptr.is_null() {
                "unknown".to_owned()
            } else {
                CStr::from_ptr(vptr).to_string_lossy().into_owned()
            };

            let mut cfg = 0u32;
            if f_create_cfg(dpy, VA_PROFILE_NONE, VA_ENTRYPOINT_VIDEO_PROC, std::ptr::null_mut(), 0, &mut cfg)
                != VA_STATUS_SUCCESS
            {
                f_terminate(dpy);
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "vaCreateConfig(VideoProc)",
                    msg: "failed".into(),
                });
            }

            let mut src_attr = VaSurfaceAttrib {
                attr_type: VA_SURFACE_ATTRIB_PIXEL_FORMAT,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VaGenericValue {
                    val_type: VA_GENERIC_VALUE_TYPE_INT,
                    _pad: 0,
                    int_val: VA_FOURCC_NV12,
                    _tail: 0,
                },
            };
            let mut dst_attr = VaSurfaceAttrib {
                attr_type: VA_SURFACE_ATTRIB_PIXEL_FORMAT,
                flags: VA_SURFACE_ATTRIB_SETTABLE,
                value: VaGenericValue {
                    val_type: VA_GENERIC_VALUE_TYPE_INT,
                    _pad: 0,
                    int_val: VA_FOURCC_RGBA,
                    _tail: 0,
                },
            };
            let mut src_surf = 0u32;
            let mut dst_surf = 0u32;
            if f_create_surfs(dpy, VA_RT_FORMAT_YUV420, src_w, src_h, &mut src_surf, 1, &mut src_attr, 1)
                != VA_STATUS_SUCCESS
            {
                f_destroy_cfg(dpy, cfg);
                f_terminate(dpy);
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "vaCreateSurfaces(src)",
                    msg: "source surface creation failed".into(),
                });
            }
            if f_create_surfs(dpy, VA_RT_FORMAT_RGB32, dst_w, dst_h, &mut dst_surf, 1, &mut dst_attr, 1)
                != VA_STATUS_SUCCESS
            {
                f_destroy_surfs(dpy, &mut src_surf, 1);
                f_destroy_cfg(dpy, cfg);
                f_terminate(dpy);
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "vaCreateSurfaces(dst)",
                    msg: "destination surface creation failed".into(),
                });
            }

            let mut ctx = 0u32;
            if f_create_ctx(dpy, cfg, dst_w as c_int, dst_h as c_int, VA_PROGRESSIVE, &mut dst_surf, 1, &mut ctx)
                != VA_STATUS_SUCCESS
            {
                f_destroy_surfs(dpy, &mut dst_surf, 1);
                f_destroy_surfs(dpy, &mut src_surf, 1);
                f_destroy_cfg(dpy, cfg);
                f_terminate(dpy);
                libc::close(fd);
                return Err(HalError::InvalidInput {
                    op: "vaCreateContext",
                    msg: "context creation failed".into(),
                });
            }

            Ok(Self {
                _libva: libva,
                _libva_drm: libva_drm,
                fd,
                dpy,
                cfg,
                ctx,
                src_surf,
                dst_surf,
                src_w,
                src_h,
                dst_w,
                dst_h,
                vendor,
                f_terminate,
                f_destroy_cfg,
                f_create_surfs,
                f_destroy_surfs,
                f_destroy_ctx,
                f_create_buf,
                f_destroy_buf,
                f_begin,
                f_render,
                f_end,
                f_sync,
                f_derive_img,
                f_destroy_img,
                f_map_buf,
                f_unmap_buf,
                f_export,
            })
        }
    }

    pub fn vendor(&self) -> &str {
        &self.vendor
    }

    /// Populate the 4K NV12 input surface with non-trivial test gradients and return
    /// a CPU copy `(y_plane, uv_plane)` for honest BEFORE CPU benchmarking.
    pub fn fill_test_nv12(&self) -> Result<(Vec<u8>, Vec<u8>), HalError> {
        let mut img = VaImage::default();
        if unsafe { (self.f_derive_img)(self.dpy, self.src_surf, &mut img) } != VA_STATUS_SUCCESS {
            return Err(HalError::InvalidInput {
                op: "vaDeriveImage(src)",
                msg: "failed".into(),
            });
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { (self.f_map_buf)(self.dpy, img.buf, &mut ptr) } != VA_STATUS_SUCCESS {
            unsafe { (self.f_destroy_img)(self.dpy, img.image_id) };
            return Err(HalError::InvalidInput {
                op: "vaMapBuffer(src)",
                msg: "failed".into(),
            });
        }
        let w = self.src_w as usize;
        let h = self.src_h as usize;
        let mut cpu_y = vec![0u8; w * h];
        let mut cpu_uv = vec![0u8; w * (h / 2)];
        unsafe {
            let y_base = ptr.cast::<u8>().add(img.offsets[0] as usize);
            let uv_base = ptr.cast::<u8>().add(img.offsets[1] as usize);
            for y in 0..h {
                let row = std::slice::from_raw_parts_mut(y_base.add(y * img.pitches[0] as usize), w);
                for (x, px) in row.iter_mut().enumerate() {
                    *px = (16 + ((x + y) % 219)) as u8;
                }
                cpu_y[y * w..(y + 1) * w].copy_from_slice(row);
            }
            for y in 0..(h / 2) {
                let row =
                    std::slice::from_raw_parts_mut(uv_base.add(y * img.pitches[1] as usize), w);
                let mut x = 0;
                while x < w {
                    row[x] = (64 + ((x >> 4) & 127)) as u8;
                    row[x + 1] = (64 + ((y >> 3) & 127)) as u8;
                    x += 2;
                }
                cpu_uv[y * w..(y + 1) * w].copy_from_slice(row);
            }
            (self.f_unmap_buf)(self.dpy, img.buf);
            (self.f_destroy_img)(self.dpy, img.image_id);
        }
        Ok((cpu_y, cpu_uv))
    }

    fn submit_one(&self, dst: VaSurfaceId, src_roi: &VaRect, dst_roi: &VaRect) -> Result<(), HalError> {
        let mut pp = VaProcPipelineParamBuf {
            surface: self.src_surf,
            _pad0: 0,
            surface_region: src_roi,
            surface_color_standard: 0,
            _pad1: 0,
            output_region: dst_roi,
            output_background_color: 0,
            output_color_standard: 0,
            pipeline_flags: 0,
            filter_flags: 0,
            tail_zeros: [0u8; 464],
        };
        let mut buf_id = 0u32;
        unsafe {
            if (self.f_create_buf)(
                self.dpy,
                self.ctx,
                VA_PROC_PIPELINE_PARAM_BUF_TYPE,
                std::mem::size_of::<VaProcPipelineParamBuf>() as u32,
                1,
                std::ptr::addr_of_mut!(pp).cast(),
                &mut buf_id,
            ) != VA_STATUS_SUCCESS
            {
                return Err(HalError::InvalidInput {
                    op: "vaCreateBuffer(VPE)",
                    msg: "failed".into(),
                });
            }
            let ok = (self.f_begin)(self.dpy, self.ctx, dst) == VA_STATUS_SUCCESS
                && (self.f_render)(self.dpy, self.ctx, &mut buf_id, 1) == VA_STATUS_SUCCESS
                && (self.f_end)(self.dpy, self.ctx) == VA_STATUS_SUCCESS;
            (self.f_destroy_buf)(self.dpy, buf_id);
            if !ok {
                return Err(HalError::InvalidInput {
                    op: "VPE render pass",
                    msg: "failed".into(),
                });
            }
        }
        Ok(())
    }

    /// Execute one synchronous `VPE 6.1` pass and export the live RGBA output surface
    /// as a zero-copy Linux `DRM_PRIME_2` `DMA-BUF`.
    pub fn process_and_export_prime(&self, src_roi: VaRect) -> Result<(u64, VpeExportedPrime), HalError> {
        validate_vpe_roi(src_roi, self.src_w, self.src_h)?;
        let dst_roi = VaRect {
            x: 0,
            y: 0,
            width: self.dst_w as u16,
            height: self.dst_h as u16,
        };
        self.submit_one(self.dst_surf, &src_roi, &dst_roi)?;
        if unsafe { (self.f_sync)(self.dpy, self.dst_surf) } != VA_STATUS_SUCCESS {
            return Err(HalError::InvalidInput {
                op: "vaSyncSurface(VPE)",
                msg: "failed".into(),
            });
        }

        // Checksum pixels to prove real non-zero VPE output
        let mut pixel_sum = 0u64;
        let mut img = VaImage::default();
        if unsafe { (self.f_derive_img)(self.dpy, self.dst_surf, &mut img) } == VA_STATUS_SUCCESS {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            if unsafe { (self.f_map_buf)(self.dpy, img.buf, &mut ptr) } == VA_STATUS_SUCCESS {
                unsafe {
                    let base = ptr.cast::<u8>().add(img.offsets[0] as usize);
                    for y in 0..(self.dst_h as usize) {
                        let row = std::slice::from_raw_parts(
                            base.add(y * img.pitches[0] as usize),
                            (self.dst_w as usize) * 4,
                        );
                        for &b in row {
                            pixel_sum += b as u64;
                        }
                    }
                    (self.f_unmap_buf)(self.dpy, img.buf);
                }
            }
            unsafe { (self.f_destroy_img)(self.dpy, img.image_id) };
        }

        let mut desc = VaDrmPrimeSurfaceDesc::default();
        let st = unsafe {
            (self.f_export)(
                self.dpy,
                self.dst_surf,
                VA_SURFACE_ATTRIB_MEM_TYPE_DRM_PRIME_2,
                VA_EXPORT_SURFACE_READ_ONLY | VA_EXPORT_SURFACE_COMPOSED_LAYERS,
                std::ptr::addr_of_mut!(desc).cast(),
            )
        };
        if st != VA_STATUS_SUCCESS || desc.num_objects == 0 || desc.objects[0].fd < 0 {
            return Err(HalError::InvalidInput {
                op: "vaExportSurfaceHandle(DRM_PRIME_2)",
                msg: format!("status={st}"),
            });
        }
        // Close any auxiliary object fds beyond object 0.
        for obj in desc.objects.iter().take((desc.num_objects as usize).min(4)).skip(1) {
            if obj.fd >= 0 {
                unsafe { libc::close(obj.fd) };
            }
        }
        Ok((
            pixel_sum,
            VpeExportedPrime {
                fd: desc.objects[0].fd,
                size_bytes: desc.objects[0].size,
                width: desc.width,
                height: desc.height,
                pitch: desc.layers[0].pitch[0],
                modifier: desc.objects[0].drm_format_modifier,
            },
        ))
    }

    /// Benchmark both synchronous and 4-surface pipelined `VPE 6.1` throughput
    /// while sampling `gpu_busy_percent` on `busy_sysfs_path`.
    pub fn benchmark_vpe(
        &self,
        frames: usize,
        busy_sysfs_path: Option<&str>,
    ) -> Result<Vpe61BenchResult, HalError> {
        if frames == 0 {
            return Err(HalError::InvalidInput {
                op: "Vpe61VisionEngine::benchmark_vpe",
                msg: "frames must be > 0".into(),
            });
        }
        let dst_roi = VaRect {
            x: 0,
            y: 0,
            width: self.dst_w as u16,
            height: self.dst_h as u16,
        };
        let base_roi = clamp_vpe_roi(640, 240, 2560, 1680, self.src_w, self.src_h);
        for _ in 0..20 {
            self.submit_one(self.dst_surf, &base_roi, &dst_roi)?;
            unsafe { (self.f_sync)(self.dpy, self.dst_surf) };
        }

        let c0 = process_cpu_ms();
        let t0 = Instant::now();
        for f in 0..frames {
            let roi = clamp_vpe_roi(512 + (f as u32 & 127), 240, 2560, 1680, self.src_w, self.src_h);
            self.submit_one(self.dst_surf, &roi, &dst_roi)?;
            unsafe { (self.f_sync)(self.dpy, self.dst_surf) };
        }
        let sync_ms = t0.elapsed().as_secs_f64() * 1e3 / frames as f64;
        let sync_cpu_ms = (process_cpu_ms() - c0) / frames as f64;

        // Pipelined 4-surface ring (eliminates per-frame sync bubble)
        let mut ring_attr = VaSurfaceAttrib {
            attr_type: VA_SURFACE_ATTRIB_PIXEL_FORMAT,
            flags: VA_SURFACE_ATTRIB_SETTABLE,
            value: VaGenericValue {
                val_type: VA_GENERIC_VALUE_TYPE_INT,
                _pad: 0,
                int_val: VA_FOURCC_RGBA,
                _tail: 0,
            },
        };
        let mut ring = [0u32; 4];
        if unsafe {
            (self.f_create_surfs)(
                self.dpy,
                VA_RT_FORMAT_RGB32,
                self.dst_w,
                self.dst_h,
                ring.as_mut_ptr(),
                4,
                &mut ring_attr,
                1,
            )
        } != VA_STATUS_SUCCESS
        {
            return Err(HalError::InvalidInput {
                op: "vaCreateSurfaces(ring4)",
                msg: "failed".into(),
            });
        }
        let ring_res: Result<(f64, f64, Option<f64>, Option<i32>), HalError> = (|| {
            for &s in &ring {
                self.submit_one(s, &base_roi, &dst_roi)?;
            }
            for &s in &ring {
                unsafe { (self.f_sync)(self.dpy, s) };
            }

            let (mut busy_sum, mut busy_n, mut busy_max) = (0i64, 0i64, 0i32);
            let cp0 = process_cpu_ms();
            let tp0 = Instant::now();
            for f in 0..frames {
                let slot = f & 3;
                if f >= 4 {
                    unsafe { (self.f_sync)(self.dpy, ring[slot]) };
                }
                let roi = clamp_vpe_roi(512 + (f as u32 & 127), 240, 2560, 1680, self.src_w, self.src_h);
                self.submit_one(ring[slot], &roi, &dst_roi)?;
                if f % 30 == 15
                    && let Some(b) = read_busy_pct(busy_sysfs_path)
                {
                    busy_sum += b as i64;
                    busy_max = busy_max.max(b);
                    busy_n += 1;
                }
            }
            for &s in &ring {
                unsafe { (self.f_sync)(self.dpy, s) };
            }
            let pipe_ms = tp0.elapsed().as_secs_f64() * 1e3 / frames as f64;
            let pipe_cpu_ms = (process_cpu_ms() - cp0) / frames as f64;
            Ok((
                pipe_ms,
                pipe_cpu_ms,
                (busy_n > 0).then(|| busy_sum as f64 / busy_n as f64),
                (busy_n > 0).then_some(busy_max),
            ))
        })();
        unsafe { (self.f_destroy_surfs)(self.dpy, ring.as_mut_ptr(), 4) };
        let (pipe_ms, pipe_cpu_ms, gpu_busy_avg_pct, gpu_busy_max_pct) = ring_res?;

        Ok(Vpe61BenchResult {
            vendor: self.vendor.clone(),
            sync_ms_per_frame: sync_ms,
            sync_cpu_ms_per_frame: sync_cpu_ms,
            pipe_ms_per_frame: pipe_ms,
            pipe_cpu_ms_per_frame: pipe_cpu_ms,
            gpu_busy_avg_pct,
            gpu_busy_max_pct,
        })
    }
}

impl Drop for Vpe61VisionEngine {
    fn drop(&mut self) {
        unsafe {
            (self.f_destroy_ctx)(self.dpy, self.ctx);
            (self.f_destroy_surfs)(self.dpy, &mut self.dst_surf, 1);
            (self.f_destroy_surfs)(self.dpy, &mut self.src_surf, 1);
            (self.f_destroy_cfg)(self.dpy, self.cfg);
            (self.f_terminate)(self.dpy);
            libc::close(self.fd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_and_amdxdna_ioctl_numbers_match_linux_uapi() {
        // Verify exact x86_64 Linux DRM ioctl encodings against <drm/drm.h> & <drm/amdxdna_accel.h>
        assert_eq!(DRM_IOCTL_GEM_CLOSE, 0x4008_6409);
        assert_eq!(DRM_IOCTL_PRIME_HANDLE_TO_FD, 0xc00c_642d);
        assert_eq!(DRM_IOCTL_PRIME_FD_TO_HANDLE, 0xc00c_642e);
        assert_eq!(DRM_IOCTL_AMDXDNA_CREATE_BO, 0xc020_6443);
        assert_eq!(DRM_IOCTL_AMDXDNA_GET_BO_INFO, 0xc030_6444);
        assert_eq!(DRM_IOCTL_AMDXDNA_SYNC_BO, 0xc018_6445);
        assert_eq!(DRM_IOCTL_AMDXDNA_GET_INFO, 0xc010_6447);
    }

    #[test]
    fn missing_xdna_path_fails_closed_cleanly() {
        assert!(Xdna2Device::open_path("/dev/accel/nonexistent_test_node").is_err());
    }

    #[test]
    fn owned_dmabuf_fd_closes_descriptor_on_drop() {
        let mut fds = [-1 as c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let fd0 = fds[0];
        let fd1 = fds[1];
        {
            let g0 = unsafe { OwnedDmabufFd::from_raw_fd(fd0) };
            let g1 = unsafe { OwnedDmabufFd::from_raw_fd(fd1) };
            assert_eq!(g0.as_raw_fd(), fd0);
            assert_eq!(g1.as_raw_fd(), fd1);
            assert!(unsafe { libc::fcntl(fd0, libc::F_GETFD) } >= 0);
        }
        assert_eq!(unsafe { libc::fcntl(fd0, libc::F_GETFD) }, -1);
        assert_eq!(unsafe { libc::fcntl(fd1, libc::F_GETFD) }, -1);
    }

    #[test]
    fn vpe_roi_and_surface_dimension_validation_fails_closed() {
        assert!(validate_vpe_roi(VaRect { x: 0, y: 0, width: 3840, height: 2160 }, 3840, 2160).is_ok());
        assert!(validate_vpe_roi(VaRect { x: -1, y: 0, width: 64, height: 64 }, 3840, 2160).is_err());
        assert!(validate_vpe_roi(VaRect { x: 0, y: -4, width: 64, height: 64 }, 3840, 2160).is_err());
        assert!(validate_vpe_roi(VaRect { x: 0, y: 0, width: 0, height: 64 }, 3840, 2160).is_err());
        assert!(validate_vpe_roi(VaRect { x: 0, y: 0, width: 64, height: 0 }, 3840, 2160).is_err());
        assert!(validate_vpe_roi(VaRect { x: 3800, y: 0, width: 64, height: 64 }, 3840, 2160).is_err());
        assert!(validate_vpe_roi(VaRect { x: 0, y: 2100, width: 64, height: 64 }, 3840, 2160).is_err());

        // Zero and odd NV12 dimensions fail closed before loading libva.
        assert!(Vpe61VisionEngine::open("/dev/dri/nonexistent", 0, 2160, 768, 768).is_err());
        assert!(Vpe61VisionEngine::open("/dev/dri/nonexistent", 3840, 0, 768, 768).is_err());
        assert!(Vpe61VisionEngine::open("/dev/dri/nonexistent", 3840, 2160, 0, 768).is_err());
        assert!(Vpe61VisionEngine::open("/dev/dri/nonexistent", 3841, 2160, 768, 768).is_err());
        assert!(Vpe61VisionEngine::open("/dev/dri/nonexistent", 3840, 2161, 768, 768).is_err());

        let clamped = clamp_vpe_roi(640, 240, 2560, 1680, 320, 240);
        assert!(validate_vpe_roi(clamped, 320, 240).is_ok());
    }
}
