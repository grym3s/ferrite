//! Type-safe `hipModuleLaunchKernel` parameter packing.
//!
//! Guarantees every `kernelParams[i]` slot points to the *address of* argument storage
//! (`addr_of!`), eliminating the bare `.cast()` double-indirection GPU fault bug.

use std::ffi::c_void;

/// Fixed-capacity stack buffer storing kernel argument values alongside their `*mut c_void` pointers.
pub struct KernelArgs<const MAX_BYTES: usize = 512, const MAX_ARGS: usize = 32> {
    storage: [u8; MAX_BYTES],
    len: usize,
    offsets: [usize; MAX_ARGS],
    n_args: usize,
}

impl<const MAX_BYTES: usize, const MAX_ARGS: usize> Default for KernelArgs<MAX_BYTES, MAX_ARGS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_BYTES: usize, const MAX_ARGS: usize> KernelArgs<MAX_BYTES, MAX_ARGS> {
    pub const fn new() -> Self {
        Self {
            storage: [0u8; MAX_BYTES],
            len: 0,
            offsets: [0usize; MAX_ARGS],
            n_args: 0,
        }
    }

    /// Append a `Copy` argument (device pointer `u64`/`*mut c_void`, scalar `u32`/`f32`, or `#[repr(C)]` struct).
    pub fn push<T: Copy>(&mut self, val: T) -> &mut Self {
        let align = std::mem::align_of::<T>().max(1);
        let size = std::mem::size_of::<T>();
        let off = self.len.div_ceil(align) * align;
        assert!(self.n_args < MAX_ARGS, "KernelArgs exceeded MAX_ARGS");
        assert!(off + size <= MAX_BYTES, "KernelArgs exceeded MAX_BYTES");
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::addr_of!(val).cast::<u8>(),
                self.storage.as_mut_ptr().add(off),
                size,
            );
        }
        self.offsets[self.n_args] = off;
        self.n_args += 1;
        self.len = off + size;
        self
    }

    /// Materialize the `kernelParams` pointer array pointing strictly into `self.storage`.
    pub fn as_param_ptrs(&mut self) -> [*mut c_void; MAX_ARGS] {
        let mut ptrs = [std::ptr::null_mut(); MAX_ARGS];
        let base = self.storage.as_mut_ptr();
        for i in 0..self.n_args {
            ptrs[i] = unsafe { base.add(self.offsets[i]).cast::<c_void>() };
        }
        ptrs
    }

    pub const fn count(&self) -> usize {
        self.n_args
    }

    pub const fn byte_len(&self) -> usize {
        self.len
    }

    /// Read back stored argument `i` as `u64` (device pointer / u64 arg).
    /// Audit-only companion of [`KernelArgs::push`]: the bounds audit and
    /// the signature tests re-read the exact packed bytes without
    /// duplicating `pack_phase_args`.
    pub fn at_u64(&self, i: usize) -> u64 {
        let off = self.offsets[i];
        u64::from_le_bytes(self.storage[off..off + 8].try_into().unwrap())
    }

    /// Read back stored argument `i` as `u32`.
    pub fn at_u32(&self, i: usize) -> u32 {
        let off = self.offsets[i];
        u32::from_le_bytes(self.storage[off..off + 4].try_into().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_ptrs_point_to_stored_value_not_raw_device_addr() {
        let dev_ptr: u64 = 0x7F00_DEAD_BEEF_0000;
        let count: u32 = 4096;
        let mut args: KernelArgs = KernelArgs::new();
        args.push(dev_ptr).push(count);
        let ptrs = args.as_param_ptrs();
        assert_eq!(args.count(), 2);
        // Dereferencing ptrs[0] must yield dev_ptr (never be equal to dev_ptr itself).
        assert_ne!(ptrs[0] as u64, dev_ptr);
        let read_back = unsafe { *(ptrs[0].cast::<u64>()) };
        assert_eq!(read_back, dev_ptr);
        let read_count = unsafe { *(ptrs[1].cast::<u32>()) };
        assert_eq!(read_count, count);
    }
}
