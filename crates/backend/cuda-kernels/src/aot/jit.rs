//! The JIT surface of the cuTile build, answered for precompiled kernels: nothing compiles at
//! runtime, so the compiler identity is fixed and only the options the host records remain.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use super::fatbin::supports_dependent_launch;
use infer_core::{Error, Result};
use std::ffi::OsString;
use std::fmt;
use std::path::Path;

/// The fixed identity of precompiled kernels, where the cuTile build reports its compiler.
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "Not const in the cuTile build, so host callers compile under either source"
)]
pub fn compiler() -> &'static str {
    "aot"
}

/// No bytecode replaces precompiled kernels.
#[must_use]
#[expect(
    clippy::missing_const_for_fn,
    reason = "Not const in the cuTile build, so host callers compile under either source"
)]
pub fn bytecode_override() -> Option<OsString> {
    None
}

/// Bounds-check overrides that change the code the compiler emits, as tuning keys record them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckOverrides {
    /// Value of the compiler's disable-check-hoisting override, when set.
    pub disable_hoisting: Option<OsString>,
    /// Value of the compiler's force-device-checks override, when set.
    pub force_device_checks: Option<OsString>,
}

/// Precompiled kernels were emitted at build time, so no runtime override applies.
#[must_use]
pub fn check_overrides() -> CheckOverrides {
    CheckOverrides::default()
}

/// Precompiled kernels never invoke a JIT compiler, so no runtime compiler binary is needed.
/// # Errors
/// Never fails; the signature matches the cuTile build's.
#[expect(
    clippy::missing_const_for_fn,
    reason = "Not const in the cuTile build, so host callers compile under either source"
)]
pub fn check_compiler() -> Result<()> {
    Ok(())
}

/// Nothing compiles at runtime, so there is no kernel cache to enable.
/// # Errors
/// Never fails; the signature matches the cuTile build's.
#[expect(
    clippy::missing_const_for_fn,
    reason = "Not const in the cuTile build, so host callers compile under either source"
)]
pub fn enable_cache() -> Result<()> {
    Ok(())
}

/// Precompiled kernels have fixed identities, so there is nothing to remember.
#[expect(
    clippy::missing_const_for_fn,
    reason = "Not const in the cuTile build, so host callers compile under either source"
)]
pub fn enable_identity_cache(_scope: &[u8], _directory: &Path) {}

/// Programmatic dependent launch requires `SM_90+` and driver `cuLaunchKernelEx` in `fatbin` builds.
/// # Errors
/// Rejects builds without `fatbin` or devices/drivers that lack PDL support.
pub fn validate_dependent_launch(ordinal: usize) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        if supports_dependent_launch(ordinal)? {
            Ok(())
        } else {
            Err(Error::unsupported(
                "programmatic dependent launch requires SM_90+ hardware and cuLaunchKernelEx",
            ))
        }
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = ordinal;
        Err(Error::unsupported(
            "programmatic dependent launch is not provided by the AOT kernel source",
        ))
    }
}

/// The options a precompiled kernel was built with, as far as the host records them.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct JitOptions {
    occupancy: Option<i32>,
}

impl JitOptions {
    /// Options recording an occupancy hint.
    #[must_use]
    #[expect(
        clippy::missing_const_for_fn,
        reason = "Not const in the cuTile build, so host callers compile under either source"
    )]
    pub fn occupancy(occupancy: i32) -> Self {
        Self {
            occupancy: Some(occupancy),
        }
    }

    /// The occupancy hint, when one is set.
    #[must_use]
    pub const fn occupancy_hint(&self) -> Option<i32> {
        self.occupancy
    }

    /// No level is pinned: precompiled kernels were built optimized.
    #[must_use]
    pub const fn opt_level(&self) -> Option<u8> {
        None
    }

    /// Precompiled kernels are never device-debug builds.
    #[must_use]
    pub const fn device_debug(&self) -> bool {
        false
    }
}

impl fmt::Debug for JitOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("JitOptions")
            .field("occupancy", &self.occupancy)
            .finish()
    }
}
