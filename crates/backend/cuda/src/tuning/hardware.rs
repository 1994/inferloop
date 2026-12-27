//! Unified hardware capability context binding driver, architecture, and vendor libraries.
//!
//! Derives hardware-first precision preference, native FP8/NVFP4 fast-path readiness, and
//! family compatibility directly from the kernel compatibility registry without per-GPU branches.
use crate::device::driver::driver_build;
use crate::device::{CudaDevice, DeviceProfile, device_error};
use crate::launch::attention_mma::catalog::shared_catalog;
use crate::launch::capability::{artifact_digests, vendor_availability};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    PROJECTION_FP8_BLOCK_NATIVE, PROJECTION_FP8_CHANNEL_CUBLASLT, PROJECTION_NVFP4_CUBLASLT,
};
use infer_cuda_kernels::contract::target::{Arch, HardwareSupport};
use infer_ir::kernel_catalog::{
    ArtifactSet, CellFamily, CellScenario, CellTarget, CudaTarget, KernelCell, NumericProfile,
    Phase, TargetDevice,
};
use infer_ir::{KernelCompatibilityEntry, KernelTierStatus, VendorLibAvailability};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock},
};

/// Canonical compatibility family key for block-scaled FP8 linear projections.
pub const FAMILY_FP8_BLOCK: &str = "fp8_block_gemm";
/// Canonical compatibility family key for channel-scaled FP8 cuBLASLt projections.
pub const FAMILY_FP8_CHANNEL: &str = "fp8_channel_gemm";
/// Canonical compatibility family key for native NVFP4 linear projections.
pub const FAMILY_NVFP4: &str = "nvfp4_gemm";
/// `TensorRates::dense` reports half of dense BF16 ops/clock/SM (two BF16 products per F32 term).
const DENSE_BF16_MULTIPLIER: u128 = 2;
/// Conservative FP8 speedup factor over BF16 on `sm_89` where `tensor_rates` is unspecified.
const ADA_FP8_SPEEDUP_ESTIMATE: f32 = 2.0;
/// Neutral speedup factor when a lower-precision path is not faster or unavailable.
const NEUTRAL_SPEEDUP: f32 = 1.0;

/// Hardware-preferred tensor-core compute precision ordered from highest throughput to fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrecisionPreference {
    F32,
    Bf16,
    Fp8,
    Nvfp4,
}

/// Immutable hardware, driver, and vendor-library snapshot resolved for one CUDA device.
#[derive(Debug, Clone)]
pub struct HardwareContext {
    profile: DeviceProfile,
    hardware_json: Arc<str>,
    arch: Arch,
    support: HardwareSupport,
    driver_api: u32,
    driver_build: Option<String>,
    vendor_libs: VendorLibAvailability,
    artifacts: ArtifactSet,
    compatibility: Box<[KernelCompatibilityEntry]>,
}

type ContextCache = Mutex<BTreeMap<(usize, u32), Arc<HardwareContext>>>;

fn context_cache() -> &'static ContextCache {
    static CACHE: OnceLock<ContextCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

impl HardwareContext {
    /// Construct a hardware context from explicit device, driver, and vendor-library facts.
    ///
    /// # Errors
    /// Returns a backend error if the device profile cannot be serialized for key construction.
    pub fn from_parts(
        profile: DeviceProfile,
        arch: Arch,
        driver_api: u32,
        driver_build: Option<String>,
        vendor_libs: VendorLibAvailability,
    ) -> Result<Self> {
        Self::from_parts_with_artifacts(
            profile,
            arch,
            driver_api,
            driver_build,
            vendor_libs,
            ArtifactSet::Assumed,
        )
    }

    fn from_parts_with_artifacts(
        profile: DeviceProfile,
        arch: Arch,
        driver_api: u32,
        driver_build: Option<String>,
        vendor_libs: VendorLibAvailability,
        artifacts: ArtifactSet,
    ) -> Result<Self> {
        let hardware_json: Arc<str> = serde_json::to_string(&profile)
            .map_err(device_error)?
            .into();
        let support = arch.hardware_support();
        let compatibility = arch
            .resolve_compatibility(driver_api, vendor_libs)
            .into_boxed_slice();
        Ok(Self {
            profile,
            hardware_json,
            arch,
            support,
            driver_api,
            driver_build,
            vendor_libs,
            artifacts,
            compatibility,
        })
    }

    /// Resolve and process-cache the hardware context for a live CUDA device.
    ///
    /// # Errors
    /// Returns a backend error if driver queries, device attributes, or profile serialization fail.
    pub fn for_device(device: &CudaDevice) -> Result<Arc<Self>> {
        let ordinal = device.ordinal();
        let driver_api = CudaDevice::driver_version()?;
        let cache = context_cache();
        let existing = cache
            .lock()
            .map_err(|_| Error::invariant("CUDA hardware context cache poisoned"))?
            .get(&(ordinal, driver_api))
            .cloned();
        if let Some(existing) = existing {
            return Ok(existing);
        }
        let vendor_libs = vendor_availability();
        let profile = device.profile()?.clone();
        let context = Arc::new(Self::from_parts_with_artifacts(
            profile,
            device.target(),
            driver_api,
            driver_build(),
            vendor_libs,
            ArtifactSet::Digested(artifact_digests().clone()),
        )?);
        let mut guard = cache
            .lock()
            .map_err(|_| Error::invariant("CUDA hardware context cache poisoned"))?;
        Ok(Arc::clone(
            guard.entry((ordinal, driver_api)).or_insert(context),
        ))
    }

    /// Driver-reported device attributes.
    #[must_use]
    pub const fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    /// Pre-serialized `DeviceProfile` JSON string used as the hardware field of persistent keys.
    #[must_use]
    pub fn hardware_json(&self) -> &str {
        &self.hardware_json
    }

    /// Target compute architecture.
    #[must_use]
    pub const fn arch(&self) -> Arch {
        self.arch
    }

    /// Architectural kernel tier and Tensor Core rate capabilities.
    #[must_use]
    pub const fn support(&self) -> HardwareSupport {
        self.support
    }

    /// Active CUDA driver API version (`major * 1000 + minor * 10`).
    #[must_use]
    pub const fn driver_api(&self) -> u32 {
        self.driver_api
    }

    /// Active OS kernel driver build line when available.
    #[must_use]
    pub fn driver_build(&self) -> Option<&str> {
        self.driver_build.as_deref()
    }

    /// Cloned owned OS kernel driver build string for legacy key structs.
    #[must_use]
    pub fn driver_build_owned(&self) -> Option<String> {
        self.driver_build.clone()
    }

    /// Availability of dynamically loaded vendor math libraries (`cublas`, `cublasLt`).
    #[must_use]
    pub const fn vendor_libs(&self) -> VendorLibAvailability {
        self.vendor_libs
    }

    /// Resolved compatibility entries across the Cartesian product of architecture, driver, and libs.
    #[must_use]
    pub fn compatibility(&self) -> &[KernelCompatibilityEntry] {
        &self.compatibility
    }

    /// Streaming multiprocessor count on this GPU.
    #[must_use]
    pub const fn multiprocessors(&self) -> u32 {
        self.profile.multiprocessors
    }

    /// Whether this driver exposes a non-empty build identity permitting persistent tuning storage.
    #[must_use]
    pub fn has_persistent_driver(&self) -> bool {
        self.driver_build
            .as_deref()
            .is_some_and(|build| !build.is_empty())
    }

    /// Resolved compatibility status for a kernel family, or `Unsupported` if unregistered.
    #[must_use]
    pub fn family_status(&self, family: &str) -> KernelTierStatus {
        self.compatibility
            .iter()
            .find(|entry| entry.family == family)
            .map_or(KernelTierStatus::Unsupported, |entry| entry.status)
    }

    /// Whether a kernel family resolved to its non-fallback accelerated tier (`Active`).
    #[must_use]
    pub fn is_family_active(&self, family: &str) -> bool {
        self.family_status(family) == KernelTierStatus::Active
    }

    /// Whether this GPU architecture provides native FP8 Tensor Core execution (`sm_89+`).
    #[must_use]
    pub const fn supports_native_fp8(&self) -> bool {
        self.support.kernels.native_fp8
    }

    /// Whether this GPU architecture provides native NVFP4 Tensor Core execution (`sm_100+`).
    #[must_use]
    pub const fn supports_native_nvfp4(&self) -> bool {
        self.support.kernels.native_nvfp4
    }

    /// Whether programmatic dependent launch (`PDL`) and clusters are supported (`sm_90+`).
    #[must_use]
    pub const fn supports_pdl(&self) -> bool {
        self.support.kernels.pdl_and_clusters
    }

    /// Whether portable `sm_80+` canonical FP8 SIMT attention artifacts are supported.
    #[must_use]
    pub const fn supports_simt_attention(&self) -> bool {
        self.support.kernels.simt_attention
    }

    /// Highest-throughput native compute precision supported by this architecture.
    #[must_use]
    pub const fn preferred_precision(&self) -> PrecisionPreference {
        if self.support.kernels.native_nvfp4 {
            PrecisionPreference::Nvfp4
        } else if self.support.kernels.native_fp8 {
            PrecisionPreference::Fp8
        } else if self.support.kernels.fatbins_sm80 {
            PrecisionPreference::Bf16
        } else {
            PrecisionPreference::F32
        }
    }

    /// Architectural peak FP8 ops/clock speedup over dense BF16 from published tensor rates.
    #[must_use]
    pub const fn fp8_speedup_over_bf16(&self) -> f32 {
        if let Some(rates) = self.support.tensor_rates
            && let Some(fp8) = rates.fp8
            && rates.dense > 0
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small architectural ops/clock integers (<= 49152) are exact in f32"
            )]
            let ratio = fp8 as f32 / (rates.dense * DENSE_BF16_MULTIPLIER) as f32;
            ratio
        } else if self.support.kernels.native_fp8 {
            ADA_FP8_SPEEDUP_ESTIMATE
        } else {
            NEUTRAL_SPEEDUP
        }
    }

    /// Architectural peak NVFP4 ops/clock speedup over dense BF16 from published tensor rates.
    #[must_use]
    pub const fn nvfp4_speedup_over_bf16(&self) -> f32 {
        if let Some(rates) = self.support.tensor_rates
            && let Some(fp4) = rates.fp4
            && rates.dense > 0
        {
            #[expect(
                clippy::cast_precision_loss,
                reason = "small architectural ops/clock integers (<= 49152) are exact in f32"
            )]
            let ratio = fp4 as f32 / (rates.dense * DENSE_BF16_MULTIPLIER) as f32;
            ratio
        } else {
            NEUTRAL_SPEEDUP
        }
    }

    /// Catalog evaluation target reflecting this hardware, driver, vendor libraries, and artifacts.
    #[must_use]
    pub fn cell_target(&self) -> CellTarget {
        CellTarget {
            device: TargetDevice::Cuda(CudaTarget {
                capability: self.arch.capability(),
                driver_api: Some(self.driver_api),
                libraries: self.vendor_libs,
            }),
            artifacts: self.artifacts.clone(),
        }
    }

    fn cell_eligible(&self, scenario: &CellScenario, cell: &KernelCell) -> bool {
        shared_catalog().is_some_and(|catalog| {
            catalog
                .eligible(scenario, &self.cell_target())
                .iter()
                .any(|candidate| candidate.id() == cell.id())
        })
    }

    /// Prefer native block-FP8 MMA fast paths when the catalog admits `PROJECTION_FP8_BLOCK_NATIVE`.
    #[must_use]
    pub fn prefers_fp8_fast_path(&self) -> bool {
        let scenario = CellScenario::new(
            CellFamily::PROJECTION,
            Phase::Prefill,
            NumericProfile::FP8_BLOCK_128,
        );
        self.cell_eligible(&scenario, &PROJECTION_FP8_BLOCK_NATIVE)
    }

    /// Prefer cuBLASLt channel-FP8 fast paths when the catalog admits
    /// `PROJECTION_FP8_CHANNEL_CUBLASLT`.
    #[must_use]
    pub fn prefers_fp8_channel_lt(&self) -> bool {
        let scenario = CellScenario::new(
            CellFamily::PROJECTION,
            Phase::Prefill,
            NumericProfile::FP8_CHANNEL,
        );
        self.cell_eligible(&scenario, &PROJECTION_FP8_CHANNEL_CUBLASLT)
    }

    /// Prefer native NVFP4 fast paths when the catalog admits `PROJECTION_NVFP4_CUBLASLT`.
    #[must_use]
    pub fn prefers_nvfp4_fast_path(&self) -> bool {
        let scenario = CellScenario::new(
            CellFamily::PROJECTION,
            Phase::Prefill,
            NumericProfile::NVFP4,
        );
        self.cell_eligible(&scenario, &PROJECTION_NVFP4_CUBLASLT)
    }
}
