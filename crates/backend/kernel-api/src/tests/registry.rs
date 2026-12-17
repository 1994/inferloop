use super::super::registry::*;
use infer_core::ErrorCode;
use infer_core::KernelId;
use infer_core::OpId;
use infer_ir::ComputeCapability;
use infer_ir::kernel_catalog::{
    CellFamily, CellId, CellRequirements, CudaCellRequirements, KernelCatalog, KernelCell,
    KernelFramework, NumericProfile, Phase, Phases,
};
use infer_ir::{
    BackendKind, BackendRequirements, CapabilityRequirements, CudaRequirements, DeviceBackend,
    NvidiaArchitecture, NvidiaCapabilities, Operation, SpeculationCapability,
};
use infer_ir::{DeviceCapabilities, OperationIr, PrecisionPlan};
use infer_spi::SourceLocation;
use infer_spi::{KernelProvider, KernelRegistration};
/// A device-free capability sample: the tests check selection, not a device.
fn capabilities() -> DeviceCapabilities {
    DeviceCapabilities {
        backend: DeviceBackend::Cuda(NvidiaCapabilities {
            architecture: NvidiaArchitecture {
                compute_major: 12,
                compute_minor: 0,
                multiprocessors: 1,
            },
            tensor_core_generation: None,
            warp_size: 32,
            graphs: false,
            tma: false,
            clusters: false,
            pinned_transfer: false,
            cuda_ipc: false,
            nvlink: false,
            gpu_direct: false,
        }),
        device: infer_core::DeviceId::ONE,
        compute_dtypes: vec![infer_ir::DType::F32],
        memory_bytes: 0,
        unified_memory: true,
        profiling: false,
        speculation: SpeculationCapability::default(),
    }
}

struct Provider;
impl KernelProvider for Provider {
    fn kernels(&self) -> Vec<KernelRegistration> {
        (1..=2)
            .map(|id| KernelRegistration {
                backend: BackendKind::Cuda,
                id: KernelId::new(id).unwrap(),
                operation: Operation::MatMul,
                precision: PrecisionPlan::f32(),
                requirements: CapabilityRequirements {
                    backend: (id == 1).then_some(BackendRequirements::Cuda(CudaRequirements {
                        tma: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                max_shape_elements: 100,
                workspace_bytes: 0,
                priority: 1,
                estimated_ns: id,
                source: SourceLocation {
                    crate_name: "test".into(),
                    file: "test.rs".into(),
                    function: "matmul".into(),
                },
            })
            .collect()
    }
}
#[test]
fn filters_capability_and_shape() {
    let mut registry = KernelRegistry::default();
    registry.register(&Provider).unwrap();
    let mut op = OperationIr {
        id: OpId::new(1).unwrap(),
        operation: Operation::MatMul,
        shape: vec![10],
        layer: None,
        requirements: CapabilityRequirements::default(),
    };
    assert_eq!(
        registry
            .select(&op, &PrecisionPlan::f32(), &capabilities(), 0)
            .unwrap()
            .id
            .get(),
        2
    );
    op.shape = vec![101];
    assert!(
        registry
            .select(&op, &PrecisionPlan::f32(), &capabilities(), 0)
            .is_err()
    );
    assert!(registry.register(&Provider).is_err());
}

static CELL: KernelCell = KernelCell::new(
    CellId::new("test.projection"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "test projection",
    CellRequirements::Cuda(CudaCellRequirements::portable(
        ComputeCapability::new(8, 0),
        12_000,
    )),
)
.serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::BF16]);

/// The test provider's kernels with a one-cell catalog; `offset` keeps kernel ids distinct.
struct Cataloged(u64);
impl KernelProvider for Cataloged {
    fn kernels(&self) -> Vec<KernelRegistration> {
        Provider
            .kernels()
            .into_iter()
            .map(|mut kernel| {
                kernel.id = KernelId::new(kernel.id.get() + self.0).unwrap();
                kernel
            })
            .collect()
    }
    fn catalog(&self) -> infer_core::Result<Option<KernelCatalog>> {
        KernelCatalog::new([&CELL]).map(Some)
    }
}

#[test]
fn a_catalog_registers_once_per_backend_with_its_kernels() {
    let mut registry = KernelRegistry::default();
    assert!(registry.catalog(BackendKind::Cuda).is_none());
    registry.register(&Cataloged(0)).unwrap();
    let catalog = registry.catalog(BackendKind::Cuda).unwrap();
    assert!(catalog.has_family(CellFamily::PROJECTION));
    assert!(registry.catalog(BackendKind::Metal).is_none());
    // A second catalog for the backend conflicts and installs none of its kernels.
    let error = registry.register(&Cataloged(10)).unwrap_err();
    assert_eq!(error.code, ErrorCode::Conflict);
    assert!(registry.get(KernelId::new(11).unwrap()).is_none());
}

/// A catalog with no kernels names no backend.
struct EmptyCataloged;
impl KernelProvider for EmptyCataloged {
    fn kernels(&self) -> Vec<KernelRegistration> {
        Vec::new()
    }
    fn catalog(&self) -> infer_core::Result<Option<KernelCatalog>> {
        KernelCatalog::new([&CELL]).map(Some)
    }
}

#[test]
fn a_catalog_without_kernels_names_no_backend() {
    let mut registry = KernelRegistry::default();
    let error = registry.register(&EmptyCataloged).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidInput);
    assert!(registry.catalog(BackendKind::Cuda).is_none());
}
