//! Ferrite v0.3 Tier 2 — `LoraRuntime`: the hot-swap state machine over
//! the frozen base weights.
//!
//! `load_adapter` parses + validates + caches an adapter (the base is
//! never touched); `activate` / `deactivate` flip the active adapter
//! without reloading the base; [`LoraRuntime::extend_plan`] appends one
//! `ferrite_lora_side_branch_v1` dispatch per active module. With no
//! adapter active the extension is a no-op — the idle decode path pays
//! zero extra kernel launches and zero extra VRAM traffic.

use std::{collections::BTreeMap, path::Path};

use crate::forward_plan::{DecodeGraphPlan, KernelStep, PlanPhase};
use crate::lora::{LoraAdapter, LoraError};
use crate::lora_apply::{RotatedSideBranch, precompute_side_branch};
use crate::lora_fp8_ttt::RotatedFp8SideBranch;

#[cfg(test)]
#[path = "lora_runtime_tests.rs"]
mod tests;

/// Manifest kernel name the side-branch steps dispatch: the live GPU
/// kernel `ferrite_lora_side_branch_v1` (`kernels/hip/gfx1201/
/// ferrite_lora_side_branch.hip`, registered in the `ferrite_lora_side_branch`
/// bundle). The plan tape carries the name; the gfx1201 backend resolves it
/// through [`crate::gfx1201_backend::LoadedKernelTable`] and packs the
/// descriptor-slot args (see `pack_phase_args`).
pub const LORA_SIDE_BRANCH_KERNEL: &str = "ferrite_lora_side_branch_v1";

/// Runtime LoRA state: a parsed-adapter cache + the active-adapter slot.
/// The base weights live outside this struct and are never modified.
#[derive(Clone, Debug, Default)]
pub struct LoraRuntime {
    adapters: BTreeMap<String, LoraAdapter>,
    active: Option<String>,
    /// Cached precomputed side branches (`A_rot`, unrotated `B`) for the active
    /// adapter; invalidated automatically on hot-swap or deactivate.
    rotated: Option<(String, Vec<RotatedSideBranch>)>,
}

impl LoraRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse + validate + cache one adapter from a .safetensors file (honoring
    /// sibling `adapter_config.json` when present). The base weights are
    /// untouched; the adapter is inert until activated.
    pub fn load_adapter(&mut self, name: &str, path: &Path) -> Result<(), LoraError> {
        let adapter = LoraAdapter::from_safetensors_path(name, path)?;
        self.adapters.insert(name.to_string(), adapter);
        Ok(())
    }

    /// Activate a cached adapter (hot-swap: replacing the active one is
    /// just activating another — no base reload).
    pub fn activate(&mut self, name: &str) -> Result<(), LoraError> {
        if !self.adapters.contains_key(name) {
            return Err(LoraError::Adapter {
                name: name.to_string(),
                msg: "adapter not loaded".into(),
            });
        }
        self.active = Some(name.to_string());
        Ok(())
    }

    /// Deactivate the active adapter (adapter off, cache kept).
    pub fn deactivate(&mut self) {
        self.active = None;
    }

    /// True when no adapter is active — the zero-overhead idle path.
    pub fn is_idle(&self) -> bool {
        self.active.is_none()
    }

    /// The active adapter, if any.
    pub fn active_adapter(&self) -> Option<&LoraAdapter> {
        self.active.as_deref().and_then(|n| self.adapters.get(n))
    }

    /// Precomputed side branches (`A_rot = A H / 128`, unrotated `B`) for the
    /// active adapter, cached under the adapter name.
    pub fn rotated_branches(&mut self) -> Option<Vec<RotatedSideBranch>> {
        let name = self.active.clone()?;
        if let Some((cached, branches)) = &self.rotated {
            if *cached == name {
                return Some(branches.clone());
            }
        }
        let adapter = self.adapters.get(&name)?;
        let branches: Vec<RotatedSideBranch> =
            adapter.modules.iter().map(precompute_side_branch).collect();
        self.rotated = Some((name, branches.clone()));
        Some(branches)
    }

    /// Quantize the active adapter's precomputed side branches to E4M3FN FP8
    /// (`4x` less VRAM and weight traffic, reserving `ttt_headroom` for live
    /// stochastic Micro-TTT).
    pub fn rotated_fp8_branches(&mut self, ttt_headroom: f32) -> Option<Vec<RotatedFp8SideBranch>> {
        let branches = self.rotated_branches()?;
        Some(
            branches
                .iter()
                .map(|b| RotatedFp8SideBranch::from_rotated_f32(b, ttt_headroom))
                .collect(),
        )
    }

    /// The active adapter's scaling (`alpha / rank`). `None` when idle.
    pub fn active_scaling(&self) -> Option<f32> {
        self.active_adapter().map(|a| a.scaling)
    }

    /// One side-branch kernel step per active module; empty when idle.
    pub fn side_branch_steps(&self) -> Vec<KernelStep> {
        let Some(adapter) = self.active_adapter() else {
            return Vec::new();
        };
        adapter
            .modules
            .iter()
            .enumerate()
            .map(|(i, m)| KernelStep {
                ordinal: i,
                kernel: LORA_SIDE_BRANCH_KERNEL,
                phase: PlanPhase::LoraSideBranch,
                layer: m.layer,
                lora_slot: Some(i),
            })
            .collect()
    }

    /// Append the active adapter's side-branch steps to a compiled decode
    /// plan. Idle -> no-op (steps and counts unchanged). Active -> one
    /// `LoraSideBranch` step per module + the matching launch-count delta.
    pub fn extend_plan(&self, plan: &mut DecodeGraphPlan) {
        let steps = self.side_branch_steps();
        let base = plan.steps.len();
        let n = steps.len();
        plan.steps
            .extend(steps.into_iter().enumerate().map(|(i, mut s)| {
                s.ordinal = base + i;
                s
            }));
        plan.counts.total_launches += n;
    }
}
