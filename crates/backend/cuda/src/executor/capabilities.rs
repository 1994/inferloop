use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::Attribute;
use infer_core::{DeviceId, Result};
use infer_ir::{
    DeviceBackend, DeviceCapabilities, DeviceIdentity, HardwareKernelMatrix, NvidiaArchitecture,
    NvidiaCapabilities, SpeculationCapability,
};

pub(super) fn query(device: &CudaDevice) -> Result<DeviceCapabilities> {
    let major = device.attribute(Attribute::ComputeMajor)?;
    let minor = device.attribute(Attribute::ComputeMinor)?;
    let target = device.target();
    Ok(DeviceCapabilities {
        backend: DeviceBackend::Cuda(NvidiaCapabilities {
            architecture: NvidiaArchitecture {
                compute_major: major,
                compute_minor: minor,
                multiprocessors: device.attribute(Attribute::Multiprocessors)?,
            },
            tensor_core_generation: target.tensor_core_generation(),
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
        compute_dtypes: target.compute_dtypes().to_vec(),
        memory_bytes: device.memory_info(ColdPath::loading())?.1,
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
