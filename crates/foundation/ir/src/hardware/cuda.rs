use serde::{Deserialize, Serialize};

/// Preserve NVIDIA architecture information instead of reducing it to generic GPU flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvidiaArchitecture {
    pub compute_major: u32,
    pub compute_minor: u32,
    pub multiprocessors: u32,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent NVIDIA hardware feature bits describe device capabilities rather than mutually exclusive runtime states"
)]
pub struct NvidiaCapabilities {
    pub architecture: NvidiaArchitecture,
    pub tensor_core_generation: Option<u16>,
    pub warp_size: u32,
    pub graphs: bool,
    pub tma: bool,
    pub clusters: bool,
    pub pinned_transfer: bool,
    pub cuda_ipc: bool,
    pub nvlink: bool,
    pub gpu_direct: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CudaRequirements {
    pub graphs: bool,
    pub tma: bool,
    pub clusters: bool,
}
impl NvidiaCapabilities {
    #[must_use]
    pub const fn satisfies(&self, r: &CudaRequirements) -> bool {
        (!r.graphs || self.graphs) && (!r.tma || self.tma) && (!r.clusters || self.clusters)
    }
}

/// Compute capability digits: `sm_<major><minor>` reads as `major * 10 + minor`.
const SM_MAJOR_SCALE: u32 = 10;
/// CUDA driver API version encoding factors (`major * 1000 + minor * 10`).
const DRIVER_MAJOR_DIVISOR: u32 = 1000;
const DRIVER_MINOR_DIVISOR: u32 = 10;

/// NVIDIA compute capability `major.minor`, ordered by generation then revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ComputeCapability {
    pub major: u32,
    pub minor: u32,
}

impl ComputeCapability {
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// The `major * 10 + minor` number artifacts and diagnostics use.
    #[must_use]
    pub const fn number(self) -> u32 {
        self.major * SM_MAJOR_SCALE + self.minor
    }

    /// The `sm_<major><minor>` spelling reported by the driver.
    #[must_use]
    pub fn label(self) -> String {
        format!("sm_{}", self.number())
    }
}

/// Runtime vendor shared library an implementation calls into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VendorLib {
    Cublas,
    CublasLt,
}

impl VendorLib {
    /// Library name matching `infer diagnose` probes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cublas => "cublas",
            Self::CublasLt => "cublasLt",
        }
    }
}

/// Host availability of dynamically loaded CUDA vendor shared libraries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VendorLibAvailability {
    pub cublas: bool,
    pub cublas_lt: bool,
}

impl VendorLibAvailability {
    /// Every vendor library present, for static hardware x CUDA projections.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            cublas: true,
            cublas_lt: true,
        }
    }

    /// Whether `lib` is available on the host.
    #[must_use]
    pub const fn has(self, lib: VendorLib) -> bool {
        match lib {
            VendorLib::Cublas => self.cublas,
            VendorLib::CublasLt => self.cublas_lt,
        }
    }
}

/// Format a CUDA driver API integer (`major * 1000 + minor * 10`) for diagnostics.
#[must_use]
pub fn format_cuda_driver(driver_api: u32) -> String {
    if driver_api == 0 {
        return "driver unavailable".to_owned();
    }
    let major = driver_api / DRIVER_MAJOR_DIVISOR;
    let minor = (driver_api % DRIVER_MAJOR_DIVISOR) / DRIVER_MINOR_DIVISOR;
    format!("CUDA {major}.{minor}")
}
