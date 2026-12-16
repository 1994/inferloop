//! The compiler context every tuning family keys its kernel identities by.
//!
//! Cached tuning records embed these fields in two encodings: the colon key of the resident
//! families and the serialized tuples of the exact and F32 attention families. Both read the
//! same snapshot here, so a field that changes emitted code reaches every key.
use crate::device::CudaDevice;
use crate::kernel_source::jit::{self as compiler, CheckOverrides, JitOptions};
use infer_core::Result;
use std::ffi::OsString;

/// One process's compiler identity for a device: what decides the code a kernel compiles to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JitIdentity {
    /// The device architecture the kernels target.
    pub(crate) architecture: String,
    /// The installed compiler's fingerprint.
    pub(crate) compiler: &'static str,
    /// A bytecode file that replaces compiler output, when configured.
    pub(crate) bytecode_override: Option<OsString>,
    /// The default compile options, as their `Debug` form prints them.
    pub(crate) options: String,
    /// Bounds-check overrides the compiler reads.
    pub(crate) overrides: CheckOverrides,
}

impl JitIdentity {
    /// The identity for kernels compiled on `device` in this process.
    ///
    /// # Errors
    /// Fails when the device profile cannot be read.
    pub(crate) fn of(device: &CudaDevice) -> Result<Self> {
        Ok(Self {
            architecture: device.profile()?.architecture.clone(),
            compiler: compiler::compiler(),
            bytecode_override: compiler::bytecode_override(),
            options: format!("{:?}", JitOptions::default()),
            overrides: compiler::check_overrides(),
        })
    }

    /// `architecture:compiler:bytecode:options:hoisting:checks`, the key the resident families
    /// store; its bytes must not change, or every cached entry misses.
    pub(crate) fn colon_key(&self) -> String {
        format!(
            "{}:{}:{:?}:{}:{:?}:{:?}",
            self.architecture,
            self.compiler,
            self.bytecode_override,
            self.options,
            self.overrides.disable_hoisting,
            self.overrides.force_device_checks,
        )
    }
}
