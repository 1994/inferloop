//! The JIT compiler's identity and options, as tuning identities record them and checks read them.
//!
//! Tuning keys embed these values in their own formats, so each is exposed as the compiler reports
//! it: changing a formatting here would invalidate every cached entry.
use super::identities;
use super::toolchain;
use crate::tile::backend_error;
use cutile::cutile_compiler::cuda_tile_runtime_utils as compiler;
use cutile::cutile_compiler::hints::CompileOptions;
use cutile::jit_cache::enable_default;
use cutile::tile_kernel::validate_programmatic_dependent_launch;
use infer_core::Result;
use std::ffi::OsString;
use std::fmt;
use std::path::Path;

/// The installed tile compiler's fingerprint.
#[must_use]
pub fn compiler() -> &'static str {
    compiler::tileiras_fingerprint()
}

/// A bytecode file that replaces the compiler's output, when one is configured.
#[must_use]
pub fn bytecode_override() -> Option<OsString> {
    compiler::bytecode_override()
}

/// Bounds-check overrides that change the code the compiler emits, as tuning keys record them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckOverrides {
    /// Value of the compiler's disable-check-hoisting override, when set.
    pub disable_hoisting: Option<OsString>,
    /// Value of the compiler's force-device-checks override, when set.
    pub force_device_checks: Option<OsString>,
}

/// The overrides the compiler sees in this process.
#[must_use]
pub fn check_overrides() -> CheckOverrides {
    let (disable_hoisting, force_device_checks) = toolchain::check_overrides();
    CheckOverrides {
        disable_hoisting,
        force_device_checks,
    }
}

/// Check that `tileiras` is reachable before initializing kernels or loading weights.
/// # Errors
/// Returns `ErrorCode::Backend` with PATH/installation guidance when `tileiras` is missing.
pub fn check_compiler() -> Result<()> {
    toolchain::check_tileiras()
}

/// Keep compiled kernels in the default on-disk cache, so later processes skip the compile.
/// # Errors
/// Returns the cache's failure to initialize.
pub fn enable_cache() -> Result<()> {
    enable_default().map_err(backend_error)
}

/// Remember kernel identities across processes of this executable, so warm starts skip lowering.
///
/// Entries live in `directory` and are scoped to `scope`, the device and driver identity the
/// caller keys its tuning by. Without a usable directory identities are derived each time.
pub fn enable_identity_cache(scope: &[u8], directory: &Path) {
    identities::enable(scope, directory);
}

/// Check that the device with `ordinal` can launch kernels with programmatic dependent launch.
/// # Errors
/// Rejects a device or driver without it.
pub fn validate_dependent_launch(ordinal: usize) -> Result<()> {
    validate_programmatic_dependent_launch(ordinal).map_err(backend_error)
}

/// Compiler options for one kernel; `Debug` prints exactly what the compiler's options print.
#[derive(Clone, Default)]
pub struct JitOptions(CompileOptions);

impl JitOptions {
    /// The defaults with the compiler's occupancy hint fixed to `occupancy`.
    #[must_use]
    pub fn occupancy(occupancy: i32) -> Self {
        Self(CompileOptions::default().occupancy(occupancy))
    }

    /// The occupancy hint, when one is set.
    #[must_use]
    pub const fn occupancy_hint(&self) -> Option<i32> {
        self.0.occupancy
    }

    /// The pinned `tileiras` optimization level; `None` leaves the compiler's default.
    #[must_use]
    pub const fn opt_level(&self) -> Option<u8> {
        self.0.opt_level
    }

    /// Whether kernels compile for device debugging.
    #[must_use]
    pub const fn device_debug(&self) -> bool {
        self.0.device_debug
    }
}

impl fmt::Debug for JitOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, formatter)
    }
}
