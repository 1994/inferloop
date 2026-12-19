mod affine;
pub mod cuda;
pub mod grouped_int;
pub mod kv_cache;
pub mod metal;
use crate::DType;
pub use affine::AffineFormat;
pub use cuda::{
    ComputeCapability, CudaRequirements, NvidiaArchitecture, NvidiaCapabilities, VendorLib,
    VendorLibAvailability, format_cuda_driver,
};
pub use grouped_int::{CodeOffset, GROUPED_INT_MAX_GROUPS, GROUPED_INT_SPAN, GroupedIntFormat};
use infer_core::{DeviceId, Error, Result};
pub use kv_cache::{KvCacheEncoding, NVFP4_KV_BLOCK, StorageUnit};
pub use metal::{MetalCapabilities, MetalRequirements};
use serde::{Deserialize, Serialize};

/// Execution API is part of compilation compatibility, independently of dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Cuda,
    Metal,
}
/// The variant is the backend discriminator. Backend-specific attributes cannot
/// coexist with a different execution API or be omitted from a CUDA device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "capabilities",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum DeviceBackend {
    Cuda(NvidiaCapabilities),
    Metal(MetalCapabilities),
}
impl DeviceBackend {
    #[must_use]
    pub const fn kind(&self) -> BackendKind {
        match self {
            Self::Cuda(_) => BackendKind::Cuda,
            Self::Metal(_) => BackendKind::Metal,
        }
    }
}
/// Checkpoint container a backend can load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointFormat {
    /// Hugging Face Safetensors.
    Safetensors,
    /// GGUF container with GGML block layouts.
    Gguf,
    /// MLX package.
    Mlx,
}

impl CheckpointFormat {
    /// Stable label used in errors and diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Safetensors => "safetensors",
            Self::Gguf => "gguf",
            Self::Mlx => "mlx",
        }
    }
}

/// Weight storage/compute encoding a backend can execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutableEncoding {
    /// F32/BF16/F16 dense weights.
    Dense,
    /// FP8 channel or block scales.
    Fp8,
    /// NVFP4 block scales.
    Nvfp4,
    /// GGML grouped integers of one block family.
    GroupedInt(GroupedIntFormat),
    /// MLX affine quantization.
    MlxAffine,
}

impl ExecutableEncoding {
    /// Stable label used in errors and diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::GroupedInt(format) => format.label(),
            Self::MlxAffine => "mlx-affine",
        }
    }
}

/// Checkpoint containers and weight encodings one backend advertises.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackendFormats {
    /// Containers the host loader may present to this backend.
    pub checkpoints: &'static [CheckpointFormat],
    /// Encodings the kernels can execute.
    pub encodings: &'static [ExecutableEncoding],
}

impl BackendFormats {
    /// Whether this backend can load `format`.
    #[must_use]
    pub fn supports_format(self, format: CheckpointFormat) -> bool {
        self.checkpoints.contains(&format)
    }

    /// Whether this backend can execute `encoding`.
    #[must_use]
    pub fn supports_encoding(self, encoding: ExecutableEncoding) -> bool {
        self.encodings.contains(&encoding)
    }

    /// Require a checkpoint format and every listed encoding.
    /// # Errors
    /// Rejects a container or encoding this backend does not declare.
    pub fn require(self, format: CheckpointFormat, encodings: &[ExecutableEncoding]) -> Result<()> {
        if !self.supports_format(format) {
            return Err(Error::unsupported(format!(
                "backend does not load {} checkpoints",
                format.label()
            )));
        }
        if let Some(encoding) = encodings
            .iter()
            .find(|encoding| !self.supports_encoding(**encoding))
        {
            return Err(Error::unsupported(format!(
                "backend does not execute {} weights",
                encoding.label()
            )));
        }
        Ok(())
    }
}

/// Which physical device a backend runs on, so replicas and devices can be told apart. It names
/// the device for operators; nothing schedules by it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceIdentity {
    /// Ordinal in the process's visible device set.
    pub ordinal: usize,
    /// The device's reported name.
    pub name: String,
    /// Architecture label, such as `sm_120`.
    pub architecture: String,
    /// PCI address `domain:bus:device.0`, unique on one host; absent where the backend has none.
    pub pci_address: Option<String>,
    pub memory_bytes: u64,
}

/// Readiness of one backend kernel tier on the active hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelTierStatus {
    /// Native precompiled or hardware-accelerated kernel path is active.
    Active,
    /// Portable fallback path is used rather than a specialized artifact.
    Fallback,
    /// Not supported on this hardware or backend.
    Unsupported,
}

/// Support status of one named backend kernel tier on the active device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelTierCapability {
    pub tier: String,
    pub status: KernelTierStatus,
}

/// Platform-level summary of which kernel tiers a backend activates on the current hardware.
///
/// Each backend populates its own tier names from its internal hardware capability table without
/// leaking backend-private ISA details into shared runtime or service code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareKernelMatrix {
    pub architecture: String,
    pub tiers: Vec<KernelTierCapability>,
}

impl HardwareKernelMatrix {
    /// Look up the reported status for `tier`, if declared by the backend.
    #[must_use]
    pub fn status(&self, tier: &str) -> Option<KernelTierStatus> {
        self.tiers
            .iter()
            .find(|entry| entry.tier == tier)
            .map(|entry| entry.status)
    }
}

/// Resolved kernel-family compatibility entry for one `(Arch, Driver, VendorLib)` point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCompatibilityEntry {
    /// Kernel family identifier (e.g., `fp8_block_gemm`, `nvfp4_gemm`, `flashinfer_prefill`).
    pub family: String,
    /// Precision/execution recipe name (e.g., `fp8-block-128`, `bf16`, `nvfp4`).
    pub recipe: String,
    /// Resolved tier readiness for this configuration.
    pub status: KernelTierStatus,
    /// Concrete kernel variant or dispatch path active under these constraints.
    pub variant: String,
    /// Explanation when falling back or unsupported (missing SM tier, old driver, missing library).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One `(GPU architecture x CUDA driver version)` cell of the static compatibility matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HardwareCompatibilityRow {
    /// Compute capability string (`sm_80`, `sm_90`, `sm_100`, `sm_120`, ...).
    pub architecture: String,
    /// Representative hardware label for human-readable matrices.
    pub label: String,
    /// Human-readable CUDA driver tier (`CUDA 12.4`, `CUDA 12.8`, `CUDA 13.2+`, ...).
    pub driver_label: String,
    /// Driver API integer (`major * 1000 + minor * 10`).
    pub driver_api: u32,
    /// Resolved kernel compatibility entries for every tracked family.
    pub entries: Vec<KernelCompatibilityEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceCapabilities {
    pub backend: DeviceBackend,
    pub device: DeviceId,
    pub compute_dtypes: Vec<DType>,
    pub memory_bytes: u64,
    pub unified_memory: bool,
    pub profiling: bool,
    /// Speculative decode support the backend can actually execute, so the engine never
    /// discovers a limitation by falling back silently per step.
    #[serde(default)]
    pub speculation: SpeculationCapability,
}
/// Speculative decode support a backend reports to the engine.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeculationCapability {
    /// Draft candidates the backend verifies per decode step; zero disables speculation.
    pub draft_depth: usize,
    /// Whether only greedy sampling is supported, because rejection needs residual sampling.
    pub greedy_only: bool,
    /// Whether a media prompt can be prefilled while draft proposals are enabled.
    ///
    /// Drafts are verified against target rows the media executor cannot produce, so a backend
    /// that binds both declares the combination here instead of failing a submitted request.
    #[serde(default)]
    pub media_prefill: bool,
}
impl SpeculationCapability {
    /// Whether one request may combine media input with speculative draft proposals.
    ///
    /// Without a loaded draft no proposal is verified, so media prefill runs on its own and the
    /// combination is trivially supported.
    #[must_use]
    pub const fn allows_media_prefill(&self) -> bool {
        self.draft_depth == 0 || self.media_prefill
    }
}
impl DeviceCapabilities {
    #[must_use]
    pub const fn backend_kind(&self) -> BackendKind {
        self.backend.kind()
    }

    /// # Errors
    /// Returns an unsupported error if backend, architecture, features, precision, or memory requirements are unavailable.
    pub fn require(&self, required: &CapabilityRequirements) -> Result<()> {
        let backend_matches = match (&self.backend, &required.backend) {
            (_, None) => true,
            (DeviceBackend::Cuda(c), Some(BackendRequirements::Cuda(r))) => c.satisfies(r),
            (DeviceBackend::Metal(c), Some(BackendRequirements::Metal(r))) => c.satisfies(r),
            _ => false,
        };
        if !backend_matches
            || required
                .compute_dtypes
                .iter()
                .any(|d| !self.compute_dtypes.contains(d))
        {
            return Err(Error::unsupported(
                "device does not meet capability requirements",
            ));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "requirements",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum BackendRequirements {
    Cuda(CudaRequirements),
    Metal(MetalRequirements),
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityRequirements {
    pub compute_dtypes: Vec<DType>,
    pub backend: Option<BackendRequirements>,
}

impl BackendKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        }
    }
    #[must_use]
    pub const fn is_device(self) -> bool {
        match self {
            Self::Cuda | Self::Metal => true,
        }
    }
}

#[cfg(test)]
mod tests;
