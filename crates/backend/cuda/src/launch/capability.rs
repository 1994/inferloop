//! What this process can launch: vendor libraries, carried kernel artifacts, and the catalog cells
//! they admit on a device.
use crate::device::image_preprocess::nvjpeg_probe_status;
use crate::device::{CudaDevice, LibraryProbeStatus, cublaslt, vendor_fp8};
use crate::kernel_source::runtime::{
    combined_attention_image, cutlass_fmha_image, cutlass_fmha_sm90a_image, deepgemm_sm90a_image,
    driver_version, flash_attention_3_sm90a_image, flashinfer_fa3_sm90a_image,
    flashinfer_prefill_image, flashinfer_qsa_image, shared_attention_image, simt_attention_image,
    vector_attention_image,
};
use infer_core::Result;
use infer_core::digest::lower_hex;
use infer_cuda_kernels::contract::catalog::{
    COMBINED_ATTENTION_ARTIFACT, CUTLASS_FMHA_ARTIFACT, CUTLASS_FMHA_SM90A_ARTIFACT,
    DEEPGEMM_ARTIFACT, FLASH_ATTENTION_3_ARTIFACT, FLASHINFER_FA3_ARTIFACT,
    FLASHINFER_PREFILL_ARTIFACT, FLASHINFER_QSA_ARTIFACT, SHARED_ATTENTION_ARTIFACT,
    SIMT_ATTENTION_ARTIFACT, VECTOR_ATTENTION_ARTIFACT, catalog,
};
use infer_ir::kernel_catalog::{
    ArtifactSet, CellTarget, CudaTarget, KernelSelectionStatus, TargetDevice,
};
use infer_ir::{VendorLib, VendorLibAvailability};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Probe status for all runtime-loaded CUDA vendor shared libraries (`cublas`, `cublasLt`, `nvjpeg`).
#[must_use]
pub fn vendor_library_probes() -> Vec<LibraryProbeStatus> {
    vec![
        cublaslt::probe_status(),
        vendor_fp8::probe_status(),
        nvjpeg_probe_status(),
    ]
}

/// Which vendor libraries load in this process.
#[must_use]
pub fn vendor_availability() -> VendorLibAvailability {
    let probes = vendor_library_probes();
    let loads = |lib: VendorLib| {
        probes
            .iter()
            .any(|probe| probe.name == lib.name() && probe.available)
    };
    VendorLibAvailability {
        cublas: loads(VendorLib::Cublas),
        cublas_lt: loads(VendorLib::CublasLt),
    }
}

/// Named kernel artifacts this build carries, paired with their SHA-256 content digests.
#[must_use]
pub(crate) fn artifact_digests() -> &'static BTreeMap<&'static str, String> {
    static DIGESTS: OnceLock<BTreeMap<&'static str, String>> = OnceLock::new();
    DIGESTS.get_or_init(|| {
        [
            (FLASHINFER_PREFILL_ARTIFACT, flashinfer_prefill_image()),
            (FLASHINFER_FA3_ARTIFACT, flashinfer_fa3_sm90a_image()),
            (FLASH_ATTENTION_3_ARTIFACT, flash_attention_3_sm90a_image()),
            (DEEPGEMM_ARTIFACT, deepgemm_sm90a_image()),
            (CUTLASS_FMHA_SM90A_ARTIFACT, cutlass_fmha_sm90a_image()),
            (FLASHINFER_QSA_ARTIFACT, flashinfer_qsa_image()),
            (CUTLASS_FMHA_ARTIFACT, cutlass_fmha_image()),
            (SIMT_ATTENTION_ARTIFACT, simt_attention_image()),
            (SHARED_ATTENTION_ARTIFACT, shared_attention_image()),
            (VECTOR_ATTENTION_ARTIFACT, vector_attention_image()),
            (COMBINED_ATTENTION_ARTIFACT, combined_attention_image()),
        ]
        .into_iter()
        .filter_map(|(name, image)| image.map(|bytes| (name, lower_hex(&Sha256::digest(bytes)))))
        .collect()
    })
}

/// Content digest of one named build artifact when this build carries it.
#[must_use]
pub(crate) fn artifact_digest(name: &str) -> Option<&'static str> {
    artifact_digests().get(name).map(String::as_str)
}

impl CudaDevice {
    /// What this process can run: this GPU, the running driver (absent when it cannot be
    /// read), the vendor libraries that load, and the kernel artifacts this build carries with
    /// their content digests. Runtime admission of a cell asks `cell.runs_on(&device.cell_target())`.
    #[must_use]
    pub fn cell_target(&self) -> CellTarget {
        CellTarget {
            device: TargetDevice::Cuda(CudaTarget {
                capability: self.target().capability(),
                driver_api: driver_version().ok(),
                libraries: vendor_availability(),
            }),
            artifacts: ArtifactSet::Digested(artifact_digests().clone()),
        }
    }

    /// Baseline resolution of every kernel-catalog point on this process's [`Self::cell_target`].
    /// # Errors
    /// Fails only if the catalog declarations are malformed.
    pub fn kernel_selections(&self) -> Result<Vec<KernelSelectionStatus>> {
        Ok(catalog()?.selections(&self.cell_target()))
    }
}
