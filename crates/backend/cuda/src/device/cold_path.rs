//! Compile-time capability for blocking CUDA device calls outside step execution.
//!
//! Only cold boundaries (loading, tuning, checkpointing, shutdown, diagnostics) may mint a
//! [`ColdPath`] token; remaining step-path sites use [`ColdPath::legacy_step_boundary`] under
//! the shrinking `COLD_PATH_LEGACY_BUDGET` ratchet in `tools/check/policy.py` (tracked in #684).

/// Zero-sized capability proving the caller is on a cold boundary, not inside a serving step.
#[derive(Debug, Clone, Copy)]
pub struct ColdPath(());

impl ColdPath {
    /// Capability for model loading, weight binding, and initial graph/pool setup.
    #[must_use]
    pub(crate) const fn loading() -> Self {
        Self(())
    }

    /// Capability for kernel autotuning, vendor probing, and benchmarks.
    #[must_use]
    pub(crate) const fn tuning() -> Self {
        Self(())
    }

    /// Capability for quiescent checkpoint capture and restore.
    #[must_use]
    pub(crate) const fn checkpoint() -> Self {
        Self(())
    }

    /// Capability for shutdown, pool retirement/rebuild, and admission-time reset.
    #[must_use]
    pub(crate) const fn shutdown() -> Self {
        Self(())
    }

    /// Capability for CLI startup diagnostics, recovery, and examples.
    #[must_use]
    pub const fn diagnostics() -> Self {
        Self(())
    }

    /// Temporary capability for existing step-path blocking calls tracked by
    /// `COLD_PATH_LEGACY_BUDGET` in `tools/check/policy.py` (tracked in #684).
    #[must_use]
    pub(crate) const fn legacy_step_boundary() -> Self {
        Self(())
    }

    /// Capability for unit tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn for_test() -> Self {
        Self(())
    }
}
