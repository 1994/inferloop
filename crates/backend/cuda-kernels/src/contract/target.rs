//! Hardware identity and the device facts that follow from it.
//!
//! The only place the host learns what an architecture can do: a new architecture changes this
//! file and its artifacts, never the host.
use infer_core::{Error, Result};
use infer_ir::{DType, HardwareKernelMatrix, KernelTierCapability, KernelTierStatus};

/// Compute capability of the device the kernels run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arch {
    Sm70,
    Sm75,
    Sm80,
    Sm86,
    Sm89,
    Sm90,
    Sm100,
    Sm103,
    Sm120,
    Other { major: u32, minor: u32 },
}

/// The portable image program targets CUDA compute capability 7.0 or later.
const PORTABLE_IMAGE_MIN_SM: u32 = 70;
/// Bidirectional encoder Tensor-Core kernels require Ampere (`sm_80`) or newer.
const ENCODER_OPS_MIN_SM: u32 = 80;
/// The image program compiled for the measured Blackwell compute capability.
const SPECIALIZED_IMAGE_SM: u32 = 120;
/// Driver API version needed to JIT the CUDA 11.8 portable PTX.
const PORTABLE_IMAGE_MIN_DRIVER: u32 = 11_080;
/// Driver API version needed to JIT the CUDA 13.4 specialized PTX.
const SPECIALIZED_IMAGE_MIN_DRIVER: u32 = 13_040;
/// Compute capability digits: `sm_<major><minor>` reads as `major * 10 + minor`.
const SM_MAJOR_SCALE: u32 = 10;
/// Dense Ampere (`sm_80`) BF16/F32-accumulate operations per SM per clock (A100 whitepaper).
const SM80_BF16: u128 = 2048;
/// Dense Hopper (`sm_90`) BF16/F32-accumulate operations per SM per clock.
const SM90_BF16: u128 = 4096;
/// Dense Hopper (`sm_90`) FP8/F32-accumulate operations per SM per clock.
const SM90_FP8: u128 = 8192;
/// Dense data-center Blackwell (`sm_100`) FP4/F32-accumulate operations per SM per clock.
const SM100_FP4: u128 = 32_768;
/// Dense data-center Blackwell (`sm_100`) FP8/F32-accumulate operations per SM per clock.
const SM100_FP8: u128 = 16_384;
/// Dense data-center Blackwell (`sm_100`) BF16/F32-accumulate operations per SM per clock.
const SM100_BF16: u128 = 8192;
/// Dense Blackwell Ultra (`sm_103`) FP4/F32-accumulate operations per SM per clock (1.5x `sm_100`).
const SM103_FP4: u128 = 49_152;
/// Dense SM120 FP4/F32-accumulate operations per SM per clock.
const SM120_FP4: u128 = 4096;
/// Dense SM120 FP8/F32-accumulate operations per SM per clock.
const SM120_FP8: u128 = 1024;
/// SM120 BF16/F32-accumulate rate; the F32-input path records two BF16 products.
const SM120_BF16: u128 = 512;
/// Minimum compute capability for portable `sm_75+` multi-architecture fatbins.
const FATBIN_SM75_MIN: u32 = 75;
/// Minimum compute capability for `sm_80+` Ampere+ multi-architecture fatbins.
const FATBIN_SM80_MIN: u32 = 80;
/// Minimum compute capability for Hopper+ PDL and thread-block clusters.
const SM90_MIN: u32 = 90;
/// The existing two-term F32 input decomposition uses two BF16 MMA products.
const DENSE_PRODUCTS: u128 = 2;

/// Image preprocessing program an architecture and driver can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageKernel {
    /// CUDA 11.8 PTX, for compute capability 7.0 or later.
    Portable,
    /// CUDA 13.4 PTX specialized for SM120.
    Sm120,
}

/// Architectural operations per SM per clock, not a table indexed by GPU marketing names.
///
/// Dense/sparse and accumulator precision must not be conflated. Sources: NVIDIA A100, Hopper,
/// Blackwell (`sm_100`/`sm_103`), and RTX Blackwell (`sm_120`) architecture whitepapers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorRates {
    /// Rate the architecture's peak is normalized to.
    pub normalization: u128,
    /// FP4 rate, when the architecture has an FP4 tensor core.
    pub fp4: Option<u128>,
    /// FP8 rate, when the architecture has an FP8 tensor core.
    pub fp8: Option<u128>,
    /// BF16 rate of one F32-input dense product.
    pub dense: u128,
}

/// Kernel family support matrix for one CUDA compute capability.
///
/// Centralizes what every kernel tier (multi-arch fatbins, Hopper+ PDL/clusters, FA4,
/// canonical FP8 SIMT attention, and native low-precision tensor cores) supports on an
/// architecture so loading, tuning, and diagnostics read one source of truth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative capability matrix reporting independent kernel-tier flags for one SM architecture"
)]
pub struct KernelSupport {
    /// Multi-arch fatbins targeting `sm_75+` (`grouped-int-dot`, `hyper-ops`, `inkling-ops`, `image-preprocess`).
    pub fatbins_sm75: bool,
    /// Multi-arch fatbins targeting `sm_80+` (`dense-gemv`, `expert-ops`, `encoder-ops`, and SIMT attention).
    pub fatbins_sm80: bool,
    /// Hopper+ programmatic dependent launch and thread-block clusters (`sm_90+`).
    pub pdl_and_clusters: bool,
    /// Precompiled Tensor-Core BF16 FA4 attention bundles (`sm_90`, `sm_100`, `sm_103`, `sm_120`).
    pub fa4_bf16: bool,
    /// Precompiled Tensor-Core FP16 FA4 attention bundle (`sm_120`).
    pub fa4_f16: bool,
    /// Multi-arch CUDA C++ canonical FP8 SIMT attention fatbins (`sm_80+`).
    pub simt_attention: bool,
    /// Native FP8 Tensor Core compute (`sm_89+`).
    pub native_fp8: bool,
    /// Native FP4 Tensor Core compute (`sm_100`, `sm_103`, `sm_120`).
    pub native_nvfp4: bool,
}

/// Complete architectural capability summary for one CUDA device target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareSupport {
    pub arch: Arch,
    pub compute_dtypes: &'static [DType],
    pub tensor_rates: Option<TensorRates>,
    pub kernels: KernelSupport,
}

/// Compute capabilities named once so the mapping carries no magic numbers.
const SM_70: (u32, u32) = (7, 0);
const SM_75: (u32, u32) = (7, 5);
const SM_80: (u32, u32) = (8, 0);
const SM_86: (u32, u32) = (8, 6);
const SM_89: (u32, u32) = (8, 9);
const SM_90: (u32, u32) = (9, 0);
const SM_100: (u32, u32) = (10, 0);
const SM_103: (u32, u32) = (10, 3);
const SM_120: (u32, u32) = (12, 0);

impl Arch {
    /// Map a driver-reported compute capability to a known profile.
    #[must_use]
    pub const fn from_sm(major: u32, minor: u32) -> Self {
        match (major, minor) {
            SM_70 => Self::Sm70,
            SM_75 => Self::Sm75,
            SM_80 => Self::Sm80,
            SM_86 => Self::Sm86,
            SM_89 => Self::Sm89,
            SM_90 => Self::Sm90,
            SM_100 => Self::Sm100,
            SM_103 => Self::Sm103,
            SM_120 => Self::Sm120,
            _ => Self::Other { major, minor },
        }
    }

    /// Parse the `sm_<major><minor>` spelling reported by the driver; the minor is one digit.
    #[must_use]
    pub fn from_sm_name(name: &str) -> Option<Self> {
        let digits = name.strip_prefix("sm_")?;
        let (major, minor) = digits.split_at(digits.len().checked_sub(1)?);
        Some(Self::from_sm(major.parse().ok()?, minor.parse().ok()?))
    }

    /// Compute dtypes this architecture executes natively.
    ///
    /// This is a capability, not a policy: which precision a checkpoint uses is declared by its
    /// model provider and resolved against this answer.
    #[must_use]
    pub const fn compute_dtypes(self) -> &'static [DType] {
        match self {
            Self::Sm100 | Self::Sm103 | Self::Sm120 => &[
                DType::F32,
                DType::Bf16,
                DType::Fp8E4M3,
                DType::Fp8E5M2,
                DType::Fp4E2M1,
            ],
            Self::Sm89 | Self::Sm90 => &[DType::F32, DType::Bf16, DType::Fp8E4M3, DType::Fp8E5M2],
            _ => &[DType::F32, DType::Bf16],
        }
    }

    /// Whether this architecture executes `dtype` natively.
    #[must_use]
    pub fn supports_compute(self, dtype: DType) -> bool {
        self.compute_dtypes().contains(&dtype)
    }

    /// Gate the FP4 tile type before allocating launch output.
    /// # Errors
    /// Hopper cannot execute native FP4; other profiles require validation.
    pub fn require_native_nvfp4(self) -> Result<()> {
        match self {
            Self::Sm100 | Self::Sm103 | Self::Sm120 => Ok(()),
            Self::Sm90 => Err(Error::unsupported(
                "sm_90 has no native FP4 type; use the DecodedBf16 model-loading policy",
            )),
            other => Err(Error::unsupported(format!(
                "native NVFP4 target {} has not been validated by this backend",
                other.name()
            ))),
        }
    }

    /// Whether the portable `sm_80+` canonical FP8 SIMT attention fatbins support this device.
    #[must_use]
    pub const fn has_simt_artifacts(self) -> bool {
        self.compute_capability() >= FATBIN_SM80_MIN
    }

    /// Whether the fused draft projection has been qualified on this device.
    #[must_use]
    pub const fn qualifies_fused_draft(self) -> bool {
        matches!(self, Self::Sm120)
    }

    /// Whether narrow prompt graphs have been qualified to use the dense layout on this device.
    #[must_use]
    pub const fn qualifies_narrow_dense(self) -> bool {
        matches!(self, Self::Sm120)
    }

    /// Tensor core rates, when they are uniquely determined by compute capability and sourced from
    /// official NVIDIA architecture whitepapers.
    ///
    /// `Sm89` stays `None` because consumer and data-center AD102 parts share `sm_89` with a 2x
    /// F32-accumulate rate split.
    #[must_use]
    pub const fn tensor_rates(self) -> Option<TensorRates> {
        match self {
            Self::Sm80 => Some(TensorRates {
                normalization: SM80_BF16,
                fp4: None,
                fp8: None,
                dense: SM80_BF16 / DENSE_PRODUCTS,
            }),
            Self::Sm90 => Some(TensorRates {
                normalization: SM90_FP8,
                fp4: None,
                fp8: Some(SM90_FP8),
                dense: SM90_BF16 / DENSE_PRODUCTS,
            }),
            Self::Sm100 => Some(TensorRates {
                normalization: SM100_FP4,
                fp4: Some(SM100_FP4),
                fp8: Some(SM100_FP8),
                dense: SM100_BF16 / DENSE_PRODUCTS,
            }),
            Self::Sm103 => Some(TensorRates {
                normalization: SM103_FP4,
                fp4: Some(SM103_FP4),
                fp8: Some(SM100_FP8),
                dense: SM100_BF16 / DENSE_PRODUCTS,
            }),
            Self::Sm120 => Some(TensorRates {
                normalization: SM120_FP4,
                fp4: Some(SM120_FP4),
                fp8: Some(SM120_FP8),
                dense: SM120_BF16 / DENSE_PRODUCTS,
            }),
            _ => None,
        }
    }

    /// Complete hardware and kernel-tier capability matrix for this architecture.
    #[must_use]
    pub const fn hardware_support(self) -> HardwareSupport {
        let sm = self.compute_capability();
        let kernels = KernelSupport {
            fatbins_sm75: sm >= FATBIN_SM75_MIN,
            fatbins_sm80: sm >= FATBIN_SM80_MIN,
            pdl_and_clusters: sm >= SM90_MIN,
            fa4_bf16: matches!(self, Self::Sm90 | Self::Sm100 | Self::Sm103 | Self::Sm120),
            fa4_f16: matches!(self, Self::Sm120),
            simt_attention: self.has_simt_artifacts(),
            native_fp8: matches!(
                self,
                Self::Sm89 | Self::Sm90 | Self::Sm100 | Self::Sm103 | Self::Sm120
            ),
            native_nvfp4: matches!(self, Self::Sm100 | Self::Sm103 | Self::Sm120),
        };
        HardwareSupport {
            arch: self,
            compute_dtypes: self.compute_dtypes(),
            tensor_rates: self.tensor_rates(),
            kernels,
        }
    }

    /// Platform kernel-tier readiness matrix derived from [`Self::hardware_support`].
    #[must_use]
    pub fn kernel_matrix(self) -> HardwareKernelMatrix {
        let support = self.hardware_support();
        let kernels = support.kernels;
        let tier = |name: &str, active: bool| KernelTierCapability {
            tier: name.to_owned(),
            status: if active {
                KernelTierStatus::Active
            } else {
                KernelTierStatus::Unsupported
            },
        };
        let fa4_bf16 = KernelTierCapability {
            tier: "fa4_bf16".to_owned(),
            status: if kernels.fa4_bf16 {
                KernelTierStatus::Active
            } else {
                KernelTierStatus::Fallback
            },
        };
        let roofline = KernelTierCapability {
            tier: "roofline_concurrency".to_owned(),
            status: if support.tensor_rates.is_some() {
                KernelTierStatus::Active
            } else {
                KernelTierStatus::Fallback
            },
        };
        HardwareKernelMatrix {
            architecture: self.name(),
            tiers: vec![
                tier("fatbins_sm75", kernels.fatbins_sm75),
                tier("fatbins_sm80", kernels.fatbins_sm80),
                tier("pdl_and_clusters", kernels.pdl_and_clusters),
                fa4_bf16,
                tier("fa4_f16", kernels.fa4_f16),
                tier("simt_attention", kernels.simt_attention),
                tier("native_fp8", kernels.native_fp8),
                tier("native_nvfp4", kernels.native_nvfp4),
                roofline,
            ],
        }
    }

    /// Whether this architecture executes the portable `sm_80+` bidirectional encoder kernels.
    #[must_use]
    pub const fn supports_encoder_ops(self) -> bool {
        self.compute_capability() >= ENCODER_OPS_MIN_SM
    }

    /// Select an image program by compute capability, including future architectures.
    /// # Errors
    /// Rejects a driver too old to load the portable program.
    pub fn image_kernel(self, driver: u32) -> Result<Option<ImageKernel>> {
        let sm = self.compute_capability();
        if sm < PORTABLE_IMAGE_MIN_SM {
            return Ok(None);
        }
        if driver < PORTABLE_IMAGE_MIN_DRIVER {
            return Err(Error::unsupported(format!(
                "CUDA driver API {driver} cannot load the image processor; CUDA 11.8 or newer is required"
            )));
        }
        Ok(Some(
            if sm == SPECIALIZED_IMAGE_SM && driver >= SPECIALIZED_IMAGE_MIN_DRIVER {
                ImageKernel::Sm120
            } else {
                ImageKernel::Portable
            },
        ))
    }

    const fn compute_capability(self) -> u32 {
        let (major, minor) = match self {
            Self::Sm70 => SM_70,
            Self::Sm75 => SM_75,
            Self::Sm80 => SM_80,
            Self::Sm86 => SM_86,
            Self::Sm89 => SM_89,
            Self::Sm90 => SM_90,
            Self::Sm100 => SM_100,
            Self::Sm103 => SM_103,
            Self::Sm120 => SM_120,
            Self::Other { major, minor } => (major, minor),
        };
        major * SM_MAJOR_SCALE + minor
    }

    /// `sm_<major><minor>` spelling used by artifacts and capability reports.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::Sm70 => "sm_70".to_owned(),
            Self::Sm75 => "sm_75".to_owned(),
            Self::Sm80 => "sm_80".to_owned(),
            Self::Sm86 => "sm_86".to_owned(),
            Self::Sm89 => "sm_89".to_owned(),
            Self::Sm90 => "sm_90".to_owned(),
            Self::Sm100 => "sm_100".to_owned(),
            Self::Sm103 => "sm_103".to_owned(),
            Self::Sm120 => "sm_120".to_owned(),
            Self::Other { major, minor } => format!("sm_{major}{minor}"),
        }
    }
}

#[cfg(test)]
mod tests;
