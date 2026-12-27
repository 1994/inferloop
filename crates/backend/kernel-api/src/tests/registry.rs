use super::super::registry::*;
use infer_core::{DeviceId, ErrorCode, KernelId, OpId};
use infer_ir::kernel_catalog::{
    ArtifactSet, CellFamily, CellId, CellRequirements, CellSource, CellTarget,
    CudaCellRequirements, CudaTarget, KernelCatalog, KernelCell, KernelFramework, MeasuredEvidence,
    MetalCellRequirements, NumericProfile, Phase, Phases, SelectionGroup, TargetDevice,
};
use infer_ir::{
    BackendKind, BackendRequirements, CapabilityRequirements, ComputeCapability, CudaRequirements,
    DType, DeviceBackend, DeviceCapabilities, NvidiaArchitecture, NvidiaCapabilities, Operation,
    OperationIr, PrecisionPlan, SpeculationCapability, VendorLibAvailability,
};
use infer_spi::{KernelProvider, KernelRegistration, SourceLocation};
use std::collections::BTreeMap;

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
        device: DeviceId::ONE,
        compute_dtypes: vec![DType::F32],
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
    // When both kernels satisfy capabilities, declaration order selects the first (id 1).
    let mut with_tma = capabilities();
    if let DeviceBackend::Cuda(cuda) = &mut with_tma.backend {
        cuda.tma = true;
    }
    assert_eq!(
        registry
            .select(&op, &PrecisionPlan::f32(), &with_tma, 0)
            .unwrap()
            .id
            .get(),
        1
    );
    op.shape = vec![101];
    assert!(
        registry
            .select(&op, &PrecisionPlan::f32(), &capabilities(), 0)
            .is_err()
    );
    assert!(registry.register(&Provider).is_err());
}

static FAST_CELL: KernelCell = KernelCell::new(
    CellId::new("test.projection.fast"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "test fast projection",
    CellRequirements::Cuda(CudaCellRequirements::portable(
        ComputeCapability::new(8, 0),
        12_000,
    )),
)
.serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::BF16])
.loads("fast-proj");

static ALT_CELL: KernelCell = KernelCell::new(
    CellId::new("test.projection.alt"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "test alt projection",
    CellRequirements::Cuda(CudaCellRequirements::portable(
        ComputeCapability::new(8, 0),
        12_000,
    )),
)
.serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::BF16])
.loads("alt-proj");

static METAL_CELL: KernelCell = KernelCell::new(
    CellId::new("test.metal.projection"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "test metal projection",
    CellRequirements::Metal(MetalCellRequirements::portable(32)),
)
.serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::F32]);

/// The test provider's kernels with a two-cell catalog; `offset` keeps kernel ids distinct.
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
        KernelCatalog::new([&FAST_CELL, &ALT_CELL]).map(Some)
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

#[test]
fn registry_proves_and_resolves_selection_groups_with_evidence() {
    let mut registry = KernelRegistry::default();
    registry.register(&Cataloged(0)).unwrap();
    let group = SelectionGroup::new(CellFamily::PROJECTION, Phases::of(&[Phase::Prefill]), None);
    let target = CellTarget {
        device: TargetDevice::Cuda(CudaTarget {
            capability: ComputeCapability::new(9, 0),
            driver_api: Some(12_800),
            libraries: VendorLibAvailability::all(),
        }),
        artifacts: ArtifactSet::Digested(BTreeMap::from([
            ("fast-proj", "digest-fast".to_owned()),
            ("alt-proj", "digest-alt".to_owned()),
        ])),
    };
    registry
        .prove_selection(BackendKind::Cuda, &group, &target)
        .unwrap();
    let scenario = group.scenario(Phase::Prefill, NumericProfile::BF16);
    let baseline = registry
        .resolve_selection(BackendKind::Cuda, &group, &scenario, &target, &[])
        .unwrap();
    assert_eq!(baseline.cell.id(), FAST_CELL.id());
    assert_eq!(baseline.source, CellSource::Baseline);

    // Fresh evidence promotes ALT_CELL; stale digest falls back to FAST_CELL.
    let fresh = MeasuredEvidence::for_cell(&ALT_CELL, &target).unwrap();
    let selected = registry
        .resolve_selection(BackendKind::Cuda, &group, &scenario, &target, &[fresh])
        .unwrap();
    assert_eq!(selected.cell.id(), ALT_CELL.id());
    assert_eq!(selected.source, CellSource::Selected);

    let stale = MeasuredEvidence::new(ALT_CELL.id(), Some("digest-old".to_owned()));
    let invalidated = registry
        .resolve_selection(BackendKind::Cuda, &group, &scenario, &target, &[stale])
        .unwrap();
    assert_eq!(invalidated.cell.id(), FAST_CELL.id());
    assert_eq!(invalidated.source, CellSource::Baseline);

    assert_eq!(
        registry
            .prove_selection(BackendKind::Metal, &group, &target)
            .unwrap_err()
            .code,
        ErrorCode::Unsupported
    );
}

/// A catalog with no kernels names no backend.
struct EmptyCataloged;
impl KernelProvider for EmptyCataloged {
    fn kernels(&self) -> Vec<KernelRegistration> {
        Vec::new()
    }
    fn catalog(&self) -> infer_core::Result<Option<KernelCatalog>> {
        KernelCatalog::new([&FAST_CELL]).map(Some)
    }
}

/// A CUDA provider that tries to register a Metal cell catalog must be rejected transactionally.
struct MismatchedCatalog;
impl KernelProvider for MismatchedCatalog {
    fn kernels(&self) -> Vec<KernelRegistration> {
        Provider.kernels()
    }
    fn catalog(&self) -> infer_core::Result<Option<KernelCatalog>> {
        KernelCatalog::new([&METAL_CELL]).map(Some)
    }
}

#[test]
fn a_catalog_without_kernels_names_no_backend() {
    let mut registry = KernelRegistry::default();
    let error = registry.register(&EmptyCataloged).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidInput);
    assert!(registry.catalog(BackendKind::Cuda).is_none());

    let mismatch = registry.register(&MismatchedCatalog).unwrap_err();
    assert_eq!(mismatch.code, ErrorCode::InvalidInput);
    assert!(registry.get(KernelId::ONE).is_none());
    assert!(registry.catalog(BackendKind::Cuda).is_none());
}
