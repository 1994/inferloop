//! In-memory device memory ledger for non-blocking serving steps.
//!
//! Tracks driver ceiling, static/context/weight overhead (reconciled with the driver only at
//! [`ColdPath`] boundaries), active/cached sequence budgets, hot prefix snapshots, and pending
//! stream-ordered frees so step code never calls `cuMemGetInfo` or blocks on `reclaim_barrier`.
use crate::constants::MIB;
use crate::device::{ColdPath, CudaDevice};
use infer_core::Result;

/// Fraction numerator of post-static usable VRAM kept free ahead of need for proactive demotion.
const HIGH_WATER_RESERVE_NUMERATOR: u64 = 1;
/// Fraction denominator of post-static usable VRAM kept free ahead of need (10%).
const HIGH_WATER_RESERVE_DENOMINATOR: u64 = 10;

/// Reconciles observed driver usage with tracked dynamic allocations without losing unquoted
/// CUDA context, graph, or allocator overhead.
#[must_use]
pub(super) const fn reconcile_static_used(
    total_bytes: u64,
    allocatable_bytes: u64,
    dynamic_used_bytes: u64,
) -> u64 {
    let observed_used = total_bytes.saturating_sub(allocatable_bytes);
    observed_used.saturating_sub(dynamic_used_bytes)
}

/// Accounting snapshot of device memory owned and reserved by one [`super::CudaExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DeviceMemoryLedger {
    total: u64,
    headroom: u64,
    driver_ceiling: Option<u64>,
    static_used: u64,
    active_sequence: u64,
    cached_shell: u64,
    hot_prefix: u64,
    pending_release: u64,
}

impl DeviceMemoryLedger {
    /// Construct a ledger seeded from one load-time observed device usage measurement.
    #[must_use]
    pub(super) const fn new(
        total: u64,
        headroom: u64,
        driver_ceiling: Option<u64>,
        initial_used: u64,
    ) -> Self {
        Self {
            total,
            headroom,
            driver_ceiling,
            static_used: initial_used,
            active_sequence: 0,
            cached_shell: 0,
            hot_prefix: 0,
            pending_release: 0,
        }
    }

    /// Upper bound respecting both driver headroom (`total - headroom`) and configured ceiling.
    #[must_use]
    pub(super) const fn effective_ceiling_bytes(&self) -> u64 {
        let physical = self.total.saturating_sub(self.headroom);
        match self.driver_ceiling {
            Some(limit) if limit < physical => limit,
            _ => physical,
        }
    }

    /// Bytes accounted to live sequences, cached shells, hot prefixes, and pending stream frees.
    #[must_use]
    pub(super) const fn dynamic_used_bytes(&self) -> u64 {
        self.active_sequence
            .saturating_add(self.cached_shell)
            .saturating_add(self.hot_prefix)
            .saturating_add(self.pending_release)
    }

    /// Estimated total driver-visible VRAM currently occupied or reserved.
    #[must_use]
    pub(super) const fn estimated_used_bytes(&self) -> u64 {
        self.static_used.saturating_add(self.dynamic_used_bytes())
    }

    /// Bytes remaining before reaching [`Self::effective_ceiling_bytes`].
    #[must_use]
    pub(super) const fn available_bytes(&self) -> u64 {
        self.effective_ceiling_bytes()
            .saturating_sub(self.estimated_used_bytes())
    }

    /// Whether estimated usage stays at or below the configured driver ceiling.
    #[must_use]
    pub(super) const fn within_ceiling(&self) -> bool {
        match self.driver_ceiling {
            Some(limit) => self.estimated_used_bytes() <= limit,
            None => true,
        }
    }

    /// Update the live hot-tier unpaged prefix snapshot charge.
    pub(super) const fn set_hot_prefix_bytes(&mut self, bytes: u64) {
        self.hot_prefix = bytes;
    }

    /// Update live active-sequence and idle cached-shell charges.
    pub(super) const fn set_sequence_bytes(&mut self, active_bytes: u64, cached_shell_bytes: u64) {
        self.active_sequence = active_bytes;
        self.cached_shell = cached_shell_bytes;
    }

    /// Charge bytes whose device free was queued behind an unfinished stream copy or event.
    #[cfg(test)]
    pub(super) const fn record_pending_release(&mut self, bytes: u64) {
        self.pending_release = self.pending_release.saturating_add(bytes);
    }

    /// Retire bytes whose queued stream-ordered free has completed.
    #[cfg(test)]
    pub(super) const fn settle_pending_release(&mut self, bytes: u64) {
        self.pending_release = self.pending_release.saturating_sub(bytes);
    }

    /// Clear all pending stream-ordered frees after a full cold drain.
    pub(super) const fn clear_pending_releases(&mut self) {
        self.pending_release = 0;
    }

    /// Whether an optional allocation of `bytes` fits while keeping `scratch` reserved.
    #[must_use]
    pub(super) const fn can_reserve_optional(&self, bytes: u64, scratch: u64) -> bool {
        self.available_bytes() >= bytes.saturating_add(scratch)
    }

    /// Proactive high-water free-byte floor to maintain ahead of demand.
    #[must_use]
    pub(super) const fn high_water_floor(&self, scratch: u64, step_snapshot_bytes: u64) -> u64 {
        let usable = self
            .effective_ceiling_bytes()
            .saturating_sub(self.static_used);
        let proactive =
            usable.saturating_mul(HIGH_WATER_RESERVE_NUMERATOR) / HIGH_WATER_RESERVE_DENOMINATOR;
        let demand_floor = scratch.saturating_add(step_snapshot_bytes);
        let proactive_floor = scratch.saturating_add(proactive);
        if demand_floor >= proactive_floor {
            demand_floor
        } else {
            proactive_floor
        }
    }

    /// Reconcile `static_used` against the driver at a [`ColdPath`] boundary.
    ///
    /// Returns the signed change in inferred static overhead (context, weights, captured graphs,
    /// and unquoted allocator blocks).
    ///
    /// # Errors
    /// Propagates driver memory query failures.
    pub(super) fn sync_cold(&mut self, device: &CudaDevice, cold: ColdPath) -> Result<i64> {
        let allocatable = device.allocatable_memory_bytes(cold)?;
        let new_static = reconcile_static_used(self.total, allocatable, self.dynamic_used_bytes());
        let previous = self.static_used;
        self.static_used = new_static;
        let delta = if new_static >= previous {
            i64::try_from(new_static - previous).unwrap_or(i64::MAX)
        } else {
            -i64::try_from(previous - new_static).unwrap_or(i64::MAX)
        };
        if delta != 0 {
            let mib = MIB as u64;
            tracing::debug!(
                target: "infer::cuda_memory",
                total_mib = self.total / mib,
                ceiling_mib = self.driver_ceiling.unwrap_or(self.total) / mib,
                static_mib = self.static_used / mib,
                dynamic_mib = self.dynamic_used_bytes() / mib,
                available_mib = self.available_bytes() / mib,
                static_delta_bytes = delta,
                "reconciled CUDA memory ledger at cold boundary"
            );
        }
        Ok(delta)
    }
}
