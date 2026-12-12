use crate::device::CudaDevice;
use crate::kernel_source::runtime::Attribute;
use infer_core::{DeviceId, Result};
use infer_ir::{
    DeviceBackend, DeviceCapabilities, DeviceIdentity, HardwareKernelMatrix, NvidiaArchitecture,
    NvidiaCapabilities, SpeculationCapability,
};

/// Compute capability major of Ampere.
const AMPERE_SM_MAJOR: u32 = 8;
/// Compute capability minor of Ada Lovelace (`sm_89`).
const ADA_SM_MINOR: u32 = 9;
/// Compute capability major of Hopper (`sm_90`), first with fourth-generation tensor cores.
const HOPPER_SM_MAJOR: u32 = 9;
/// Compute capability major of data-center Blackwell (`sm_100` / `sm_103`).
const BLACKWELL_DC_SM_MAJOR: u32 = 10;
/// Compute capability major of consumer Blackwell (`sm_120`).
const BLACKWELL_SM_MAJOR: u32 = 12;
/// Third-generation tensor cores (Ampere).
const AMPERE_TENSOR_CORE_GENERATION: u16 = 3;
/// Fourth-generation tensor cores (Ada Lovelace and Hopper).
const FOURTH_TENSOR_CORE_GENERATION: u16 = 4;
/// Fifth-generation tensor cores (Blackwell).
const FIFTH_TENSOR_CORE_GENERATION: u16 = 5;

pub(super) fn query(device: &CudaDevice) -> Result<DeviceCapabilities> {
    let major = device.attribute(Attribute::ComputeMajor)?;
    let minor = device.attribute(Attribute::ComputeMinor)?;
    Ok(DeviceCapabilities {
        backend: DeviceBackend::Cuda(NvidiaCapabilities {
            architecture: NvidiaArchitecture {
                compute_major: major,
                compute_minor: minor,
                multiprocessors: device.attribute(Attribute::Multiprocessors)?,
            },
            tensor_core_generation: match (major, minor) {
                (AMPERE_SM_MAJOR, m) if m < ADA_SM_MINOR => Some(AMPERE_TENSOR_CORE_GENERATION),
                (AMPERE_SM_MAJOR, ADA_SM_MINOR) | (HOPPER_SM_MAJOR, _) => {
                    Some(FOURTH_TENSOR_CORE_GENERATION)
                }
                (BLACKWELL_DC_SM_MAJOR | BLACKWELL_SM_MAJOR, _) => {
                    Some(FIFTH_TENSOR_CORE_GENERATION)
                }
                _ => None,
            },
            warp_size: device.attribute(Attribute::WarpSize)?,
            graphs: true,
            // Advertise only features exposed by this provider, not untested hardware paths.
            tma: false,
            clusters: false,
            pinned_transfer: false,
            cuda_ipc: false,
            nvlink: false,
            gpu_direct: false,
        }),
        device: DeviceId::new(device.ordinal() as u64 + 1)?,
        compute_dtypes: device.target().compute_dtypes().to_vec(),
        memory_bytes: device.memory_info()?.1,
        unified_memory: false,
        profiling: false,

        speculation: SpeculationCapability::default(),
    })
}

/// Platform kernel-tier readiness matrix derived from the device's architecture support table.
pub(super) fn kernel_matrix(device: &CudaDevice) -> HardwareKernelMatrix {
    device.kernel_matrix()
}

/// The device's identity as `/health` and inspection report it.
pub(super) fn identity(device: &CudaDevice) -> Result<DeviceIdentity> {
    let profile = device.profile()?;
    Ok(DeviceIdentity {
        ordinal: device.ordinal(),
        name: profile.name.clone(),
        architecture: profile.architecture.clone(),
        pci_address: Some(format!(
            "{:04x}:{:02x}:{:02x}.0",
            device.attribute(Attribute::PciDomain)?,
            device.attribute(Attribute::PciBus)?,
            device.attribute(Attribute::PciDevice)?,
        )),
        memory_bytes: profile.total_memory_bytes,
    })
}
