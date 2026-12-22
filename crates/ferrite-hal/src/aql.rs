//! Direct 64-byte HSA AQL kernel dispatch packet and recorded `AqlTape` builder.
//!
//! Matches the AMDGPU HSA 1.2 AQL specification for direct AQL submission
//! without C++ plugin `strcmp` or `std::mutex` overhead.

pub const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
pub const HSA_PACKET_HEADER_BARRIER: u16 = 1 << 8;
pub const HSA_FENCE_SCOPE_NONE: u16 = 0;
pub const HSA_FENCE_SCOPE_AGENT: u16 = 1;
pub const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

/// Exact 64-byte `hsa_kernel_dispatch_packet_t` layout (HSA Runtime Spec 1.2).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsaKernelDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

const _: () = {
    assert!(std::mem::size_of::<HsaKernelDispatchPacket>() == 64);
    assert!(std::mem::align_of::<HsaKernelDispatchPacket>() == 64);
};

impl HsaKernelDispatchPacket {
    /// Construct a 1D–3D kernel dispatch packet with explicit barrier and fence scopes.
    /// Notice: `private_segment_size` is hardcoded to `0` by our zero-spill invariant!
    #[allow(clippy::too_many_arguments)]
    pub const fn new_zero_spill(
        kernel_object: u64,
        kernarg_address: u64,
        grid: [u32; 3],
        block: [u16; 3],
        lds_bytes: u32,
        barrier: bool,
        acq_scope: u16,
        rel_scope: u16,
    ) -> Self {
        let mut header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
        if barrier {
            header |= HSA_PACKET_HEADER_BARRIER;
        }
        header |= (acq_scope & 0x3) << 9;
        header |= (rel_scope & 0x3) << 11;
        let dims: u16 = if grid[2] > 1 || block[2] > 1 {
            3
        } else if grid[1] > 1 || block[1] > 1 {
            2
        } else {
            1
        };
        Self {
            header,
            setup: dims,
            workgroup_size_x: block[0],
            workgroup_size_y: block[1],
            workgroup_size_z: block[2],
            reserved0: 0,
            grid_size_x: grid[0] * (block[0] as u32),
            grid_size_y: grid[1] * (block[1] as u32),
            grid_size_z: grid[2] * (block[2] as u32),
            private_segment_size: 0,
            group_segment_size: lds_bytes,
            kernel_object,
            kernarg_address,
            reserved2: 0,
            completion_signal: 0,
        }
    }
}

/// Pre-recorded flat sequence of AQL dispatch packets for zero-branch, zero-alloc replay
/// keyed by exact decode/verify batch geometry (no 48-slot adaptive thrashing).
#[derive(Clone, Debug, Default)]
pub struct AqlTape {
    pub packets: Vec<HsaKernelDispatchPacket>,
}

impl AqlTape {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            packets: Vec::with_capacity(cap),
        }
    }

    pub fn push(&mut self, pkt: HsaKernelDispatchPacket) {
        self.packets.push(pkt);
    }

    pub fn len(&self) -> usize {
        self.packets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.packets.is_empty()
    }
}
