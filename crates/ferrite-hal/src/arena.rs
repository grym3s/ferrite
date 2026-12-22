//! Static VRAM arena carver and 64-byte H2D `StepControl` staging slot for discrete `gfx1201`.
//!
//! Enforces `align_up(n, align) = n.div_ceil(align) * align` (never bare `div_ceil`!).

use crate::HalError;

/// Always rounds `n` UP to the next multiple of `align` (power of two or arbitrary positive).
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align > 0);
    n.div_ceil(align) * align
}

/// Bit 16 of [`StepControlSlot::flags`]: when set, bits `[4*i .. 4*i+4)` carry the
/// physical slot ID (`0..=15`) for active batch lane `i` (`0..=3`), allowing
/// active-slot compaction without moving per-slot device state.
pub const FERRITE_CTRL_FLAG_SLOT_MAP: u32 = 0x10000;

/// 64-byte cache-line aligned control block copied asynchronously H2D once per decode/verify step
/// over OCuLink PCIe x4 (replaces UMA spin-poll mailbox on discrete dGPUs).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepControlSlot {
    pub step_index: u32,
    pub batch_tokens: u32,
    pub num_seqs_decode: u32,
    pub draft_window: u32,
    pub accepted_tokens: u32,
    pub gdn_ping_pong: u32,
    pub qsa_exact_bound: u32,
    pub flags: u32,
    pub seq_pos: [u32; 4],
    pub reserved: [u32; 4],
}

impl StepControlSlot {
    /// Pack physical slot IDs (`0..=3`) for active batch indices `0..slots.len()`
    /// into `StepControlSlot::flags` (bit 16 valid flag + 4-bit slot ID per lane).
    #[inline]
    pub fn pack_slot_map(slots: &[u32]) -> u32 {
        debug_assert!(slots.len() <= 4);
        let mut flags = FERRITE_CTRL_FLAG_SLOT_MAP;
        for (i, &s) in slots.iter().enumerate().take(4) {
            debug_assert!(s < 16);
            flags |= (s & 0xF) << (i * 4);
        }
        flags
    }

    /// Decode physical slot ID for `batch_idx` from `flags`, matching `ferrite_ctrl_slot_id`.
    #[inline]
    pub const fn decode_slot_id(flags: u32, batch_idx: u32) -> u32 {
        if (flags & FERRITE_CTRL_FLAG_SLOT_MAP) != 0 {
            (flags >> (batch_idx * 4)) & 0xF
        } else {
            batch_idx
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<StepControlSlot>() == 64);
    assert!(std::mem::align_of::<StepControlSlot>() == 64);
};

/// Logical sub-allocation inside a pre-allocated discrete VRAM arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramSlice {
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Zero-alloc steady-state bump carver over a single pre-sized VRAM arena (`hipMalloc`).
/// Call [`VramArenaPlanner::freeze`] after startup declare so steady-state decode guarantees
/// `0` dynamic allocations.
#[derive(Clone, Debug)]
pub struct VramArenaPlanner {
    capacity_bytes: usize,
    cursor_bytes: usize,
    frozen: bool,
}

impl VramArenaPlanner {
    pub const fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            cursor_bytes: 0,
            frozen: false,
        }
    }

    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Whether [`VramArenaPlanner::freeze`] has locked the steady state.
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub const fn used_bytes(&self) -> usize {
        self.cursor_bytes
    }

    pub const fn remaining_bytes(&self) -> usize {
        self.capacity_bytes.saturating_sub(self.cursor_bytes)
    }

    /// Carve `bytes` aligned to `align` (minimum 256 B for RDNA 4 MALL cache lines).
    pub fn carve_bytes(&mut self, bytes: usize, align: usize) -> Result<VramSlice, HalError> {
        if self.frozen {
            return Err(HalError::SteadyStateAlloc {
                kind: "VramArenaPlanner::carve_bytes",
            });
        }
        let eff_align = align.max(256);
        let start = align_up(self.cursor_bytes, eff_align);
        let aligned_len = align_up(bytes, 64);
        let end = start.checked_add(aligned_len).ok_or(HalError::ArenaOom {
            requested: aligned_len,
            remaining: self.remaining_bytes(),
        })?;
        if end > self.capacity_bytes {
            return Err(HalError::ArenaOom {
                requested: aligned_len,
                remaining: self.remaining_bytes(),
            });
        }
        self.cursor_bytes = end;
        Ok(VramSlice {
            byte_offset: start,
            byte_len: bytes,
        })
    }

    /// Carve `count` `f32` elements rounded up to a 16-float (64 B) multiple.
    pub fn carve_f32(&mut self, count: usize) -> Result<VramSlice, HalError> {
        let floats_aligned = align_up(count, 16);
        self.carve_bytes(floats_aligned * std::mem::size_of::<f32>(), 256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_never_shrinks() {
        assert_eq!(align_up(1, 16), 16);
        assert_eq!(align_up(16, 16), 16);
        assert_eq!(align_up(17, 16), 32);
        assert_eq!(align_up(2048, 16), 2048);
    }

    #[test]
    fn arena_enforces_freeze_and_alignment() {
        let mut a = VramArenaPlanner::new(4096);
        let s0 = a.carve_f32(17).unwrap();
        assert_eq!(s0.byte_offset, 0);
        assert_eq!(s0.byte_len, 32 * 4);
        let s1 = a.carve_f32(10).unwrap();
        assert_eq!(s1.byte_offset, 256);
        a.freeze();
        assert!(matches!(
            a.carve_f32(4),
            Err(HalError::SteadyStateAlloc { .. })
        ));
    }

    #[test]
    fn step_control_slot_map_round_trip() {
        for slots in [&[0u32][..], &[2], &[1, 3], &[3, 0, 2, 1]] {
            let flags = StepControlSlot::pack_slot_map(slots);
            assert_ne!(flags & FERRITE_CTRL_FLAG_SLOT_MAP, 0);
            for (i, &expected) in slots.iter().enumerate() {
                assert_eq!(
                    StepControlSlot::decode_slot_id(flags, i as u32),
                    expected,
                    "slots={slots:?} lane={i}"
                );
            }
        }
        // Legacy flags == 0 (or any flags without bit 16 set) maps identity batch_idx -> batch_idx.
        for batch_idx in 0..4u32 {
            assert_eq!(StepControlSlot::decode_slot_id(0, batch_idx), batch_idx);
            assert_eq!(StepControlSlot::decode_slot_id(0x0000_BEEF, batch_idx), batch_idx);
        }
    }
}
