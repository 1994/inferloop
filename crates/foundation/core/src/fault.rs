//! Typed facts about failures that people act on.
//!
//! A [`Fault`] records what went wrong as data: the object involved and the numbers that decided
//! it. Error codes, retry decisions and the human report in `infer-explain` all read these facts
//! instead of parsing a message. Variants are added only for failures that have a consumer, and
//! the enum is deliberately exhaustive so every consumer must take a position on a new one.
use crate::ErrorCode;
use serde::{Deserialize, Serialize};

/// One known failure, with the facts a person needs to act on it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Fault {
    /// A weight that has to be copied through host memory is larger than the per-weight limit.
    HostStagingExceeded {
        /// Checkpoint name of the weight.
        tensor: String,
        /// Bytes the host copy needs.
        bytes: u64,
        /// Per-weight host copy limit in bytes.
        limit: u64,
    },
    /// The device memory plan does not fit: something must stay resident and the budget is short.
    DeviceMemoryShort {
        /// What needs the memory, such as "checkpoint payload" or "expert bank".
        what: String,
        /// Bytes it needs.
        needed: u64,
        /// Bytes the budget leaves for it.
        available: u64,
    },
    /// The driver refused a device allocation for lack of memory.
    DeviceOutOfMemory {
        /// Bytes the failed allocation asked for, when the caller knows.
        requested: Option<u64>,
        /// The driver's report, verbatim.
        driver: String,
    },
    /// The selected GPU could not be opened.
    DeviceUnavailable {
        /// Device ordinal that was requested.
        device: usize,
        /// The driver's or runtime's reason.
        reason: String,
    },
    /// An external tool the backend runs at load time is not on `PATH`.
    ToolMissing {
        /// Executable name.
        tool: String,
        /// An installed copy found outside `PATH`, if any.
        found_at: Option<String>,
    },
    /// A vendor library that the model needs could not be opened.
    LibraryMissing {
        /// Library name, such as "cuBLAS".
        library: String,
        /// The loader's reason for the last candidate.
        reason: String,
    },
    /// The model files do not contain a tensor the model needs.
    TensorMissing {
        /// Checkpoint name of the tensor.
        tensor: String,
    },
}

impl Fault {
    /// The stable error code this fault reports under.
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::HostStagingExceeded { .. }
            | Self::DeviceMemoryShort { .. }
            | Self::DeviceOutOfMemory { .. } => ErrorCode::Capacity,
            Self::DeviceUnavailable { .. }
            | Self::ToolMissing { .. }
            | Self::LibraryMissing { .. } => ErrorCode::Backend,
            Self::TensorMissing { .. } => ErrorCode::InvalidInput,
        }
    }

    /// Stable snake-case name of the variant, the `kind` field of its serialized form.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::HostStagingExceeded { .. } => "host_staging_exceeded",
            Self::DeviceMemoryShort { .. } => "device_memory_short",
            Self::DeviceOutOfMemory { .. } => "device_out_of_memory",
            Self::DeviceUnavailable { .. } => "device_unavailable",
            Self::ToolMissing { .. } => "tool_missing",
            Self::LibraryMissing { .. } => "library_missing",
            Self::TensorMissing { .. } => "tensor_missing",
        }
    }

    /// Whether more device memory (a larger budget, fewer resident features, or memory freed by
    /// other processes) could make the failed operation succeed.
    #[must_use]
    pub const fn is_device_memory(&self) -> bool {
        match self {
            Self::DeviceMemoryShort { .. } | Self::DeviceOutOfMemory { .. } => true,
            Self::HostStagingExceeded { .. }
            | Self::DeviceUnavailable { .. }
            | Self::ToolMissing { .. }
            | Self::LibraryMissing { .. }
            | Self::TensorMissing { .. } => false,
        }
    }

    /// One-line summary used as the error message; `infer-explain` renders the full report.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::HostStagingExceeded {
                tensor,
                bytes,
                limit,
            } => format!(
                "weight {tensor} needs a {bytes}-byte host copy, above the {limit}-byte limit"
            ),
            Self::DeviceMemoryShort {
                what,
                needed,
                available,
            } => format!("{what} needs {needed} bytes of device memory, {available} available"),
            Self::DeviceOutOfMemory {
                requested: Some(bytes),
                driver,
            } => format!("device allocation of {bytes} bytes failed: {driver}"),
            Self::DeviceOutOfMemory {
                requested: None,
                driver,
            } => format!("device allocation failed: {driver}"),
            Self::DeviceUnavailable { device, reason } => {
                format!("CUDA device {device} is not available: {reason}")
            }
            Self::ToolMissing {
                tool,
                found_at: Some(path),
            } => format!("`{tool}` is not on PATH (found at {path})"),
            Self::ToolMissing {
                tool,
                found_at: None,
            } => format!("`{tool}` is not on PATH"),
            Self::LibraryMissing { library, reason } => {
                format!("{library} is not available: {reason}")
            }
            Self::TensorMissing { tensor } => format!("missing tensor {tensor}"),
        }
    }
}
