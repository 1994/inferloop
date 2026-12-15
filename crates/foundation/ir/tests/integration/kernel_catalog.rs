use infer_core::Result;
use infer_ir::kernel_catalog::{
    ArtifactSet, AttentionGeometry, CellFamily, CellGeometry, CellId, CellRequirements,
    CellScenario, CellTarget, CudaCellRequirements, CudaTargets, DimSet, Framework, KernelCatalog,
    KernelCell, NumericContract, Phase, Phases, Rejection, TargetDevice,
};
use infer_ir::{
    ComputeCapability, KernelCompatibilityEntry, KernelTierStatus, KvCacheEncoding, VendorLib,
    VendorLibAvailability,
};
use std::collections::BTreeSet;

const ATTENTION: CellFamily = CellFamily::new("attention");
const AMPERE: ComputeCapability = ComputeCapability::new(8, 0);
const HOPPER: ComputeCapability = ComputeCapability::new(9, 0);
const BLACKWELL: ComputeCapability = ComputeCapability::new(12, 0);
const SPECIALIZED: &str = "specialized-prefill";

const fn requirements(targets: CudaTargets, library: Option<VendorLib>) -> CellRequirements {
    CellRequirements::Cuda(CudaCellRequirements {
        targets,
        driver_api: 12_040,
        library,
    })
}

/// An architecture-specialized prefill: Hopper only, FP8 KV only, head dims up to 256.
const SPECIALIZED_PREFILL: KernelCell = KernelCell {
    id: CellId::new("attention.prefill.specialized"),
    family: ATTENTION,
    framework: Framework::FlashInfer,
    label: "specialized prefill",
    phases: Phases::of(&[Phase::Prefill]),
    contract: NumericContract {
        profiles: &["bf16"],
        kv: &[KvCacheEncoding::Fp8E4m3],
    },
    geometry: CellGeometry {
        head_dims: DimSet::UpTo(256),
        lane_multiple: 64,
        page_tokens: DimSet::OneOf(&[16, 32, 64]),
    },
    requires: requirements(CudaTargets::Exactly(HOPPER), None),
    artifact: Some(SPECIALIZED),
};

/// A portable implementation of the same contract that covers every phase and KV encoding.
const PORTABLE: KernelCell = KernelCell {
    id: CellId::new("attention.portable"),
    family: ATTENTION,
    framework: Framework::Aot,
    label: "portable split-kv",
    phases: Phases::ALL,
    contract: NumericContract {
        profiles: &["bf16"],
        kv: &[
            KvCacheEncoding::F32,
            KvCacheEncoding::Bf16,
            KvCacheEncoding::Fp8E4m3,
        ],
    },
    geometry: CellGeometry::ANY,
    requires: requirements(CudaTargets::From(AMPERE), None),
    artifact: None,
};

/// A cell of another numeric contract, never a substitute for `bf16`.
const CANONICAL: KernelCell = KernelCell {
    id: CellId::new("attention.canonical"),
    contract: NumericContract {
        profiles: &["canonical-f32"],
        kv: &[KvCacheEncoding::Fp8E4m3],
    },
    ..PORTABLE
};

static CELLS: &[&KernelCell] = &[&SPECIALIZED_PREFILL, &PORTABLE, &CANONICAL];

fn catalog() -> Result<KernelCatalog> {
    KernelCatalog::new(CELLS.iter().copied())
}

fn target(capability: ComputeCapability) -> CellTarget {
    CellTarget {
        device: TargetDevice::Cuda {
            capability,
            driver_api: Some(13_000),
            libraries: VendorLibAvailability::all(),
        },
        artifacts: ArtifactSet::Present(BTreeSet::from([SPECIALIZED])),
    }
}

const fn prefill(head_dim: usize, kv: KvCacheEncoding) -> CellScenario<'static> {
    CellScenario {
        family: ATTENTION,
        phase: Phase::Prefill,
        profile: "bf16",
        kv: Some(kv),
        attention: Some(AttentionGeometry {
            head_dim,
            lanes: 128,
            page_tokens: 32,
        }),
    }
}

#[test]
fn different_devices_resolve_one_scenario_to_different_cells() -> Result<()> {
    let catalog = catalog()?;
    let scenario = prefill(128, KvCacheEncoding::Fp8E4m3);
    let hopper = catalog.resolve(&scenario, &target(HOPPER))?;
    assert_eq!(hopper.cell.id, SPECIALIZED_PREFILL.id);
    let blackwell = catalog.resolve(&scenario, &target(BLACKWELL))?;
    assert_eq!(blackwell.cell.id, PORTABLE.id);
    let specialized = &blackwell.rejected[0];
    assert_eq!(specialized.cell, SPECIALIZED_PREFILL.id);
    assert_eq!(
        specialized.reasons,
        vec![Rejection::Architecture {
            required: CudaTargets::Exactly(HOPPER),
            found: BLACKWELL,
        }]
    );
    assert_eq!(
        specialized.reasons[0].to_string(),
        "built for sm_90 only (got sm_120)"
    );
    Ok(())
}

#[test]
fn one_device_serves_each_phase_and_shape_from_the_cell_that_covers_it() -> Result<()> {
    let catalog = catalog()?;
    let hopper = target(HOPPER);
    let decode = CellScenario {
        phase: Phase::Decode,
        ..prefill(128, KvCacheEncoding::Fp8E4m3)
    };
    for (scenario, reason) in [
        (decode, Rejection::Phase(Phase::Decode)),
        (
            prefill(128, KvCacheEncoding::Bf16),
            Rejection::KvEncoding(KvCacheEncoding::Bf16),
        ),
        (
            prefill(512, KvCacheEncoding::Fp8E4m3),
            Rejection::HeadDim(512),
        ),
    ] {
        let resolution = catalog.resolve(&scenario, &hopper)?;
        assert_eq!(resolution.cell.id, PORTABLE.id);
        assert_eq!(resolution.rejected[0].reasons, vec![reason]);
    }
    Ok(())
}

#[test]
fn missing_artifacts_and_libraries_are_rejected_before_loading() -> Result<()> {
    let catalog = catalog()?;
    let mut hopper = target(HOPPER);
    hopper.artifacts = ArtifactSet::Present(BTreeSet::new());
    let resolution = catalog.resolve(&prefill(128, KvCacheEncoding::Fp8E4m3), &hopper)?;
    assert_eq!(resolution.cell.id, PORTABLE.id);
    assert_eq!(
        resolution.rejected[0].reasons,
        vec![Rejection::Artifact(SPECIALIZED)]
    );
    let cublas = KernelCell {
        requires: requirements(CudaTargets::From(AMPERE), Some(VendorLib::CublasLt)),
        ..PORTABLE
    };
    let without_lt = CellTarget {
        device: TargetDevice::Cuda {
            capability: HOPPER,
            driver_api: Some(12_000),
            libraries: VendorLibAvailability {
                cublas: true,
                cublas_lt: false,
            },
        },
        artifacts: ArtifactSet::Assumed,
    };
    let reasons = cublas.device_rejections(&without_lt);
    assert_eq!(
        reasons,
        vec![
            Rejection::Driver {
                required: 12_040,
                found: 12_000
            },
            Rejection::Library(VendorLib::CublasLt),
        ]
    );
    assert_eq!(
        reasons.iter().map(ToString::to_string).collect::<Vec<_>>(),
        [
            "requires CUDA 12.4+ (got CUDA 12.0)",
            "cublasLt unavailable"
        ]
    );
    Ok(())
}

#[test]
fn no_eligible_cell_is_an_explicit_error_never_another_contract() -> Result<()> {
    let catalog = catalog()?;
    let scenario = CellScenario {
        profile: "fp16",
        ..prefill(128, KvCacheEncoding::Fp8E4m3)
    };
    let error = catalog
        .resolve(&scenario, &target(HOPPER))
        .expect_err("no fp16 cell");
    let message = error.to_string();
    assert!(
        message.contains("no attention cell for prefill fp16"),
        "{message}"
    );
    assert!(message.contains("attention.canonical"), "{message}");
    let old = CellTarget::cuda_architecture(ComputeCapability::new(7, 5));
    assert!(
        catalog
            .resolve(&prefill(128, KvCacheEncoding::Fp8E4m3), &old)
            .is_err()
    );
    Ok(())
}

#[test]
fn malformed_or_duplicate_declarations_are_rejected() {
    static DUPLICATE: &[&KernelCell] = &[&PORTABLE, &PORTABLE];
    static UPPERCASE: KernelCell = KernelCell {
        id: CellId::new("Attention.Portable"),
        ..PORTABLE
    };
    static NO_PHASE: KernelCell = KernelCell {
        phases: Phases::of(&[]),
        ..PORTABLE
    };
    static ZERO_LANES: KernelCell = KernelCell {
        geometry: CellGeometry {
            lane_multiple: 0,
            ..CellGeometry::ANY
        },
        ..PORTABLE
    };
    static EMPTY_DIMS: KernelCell = KernelCell {
        geometry: CellGeometry {
            head_dims: DimSet::OneOf(&[]),
            ..CellGeometry::ANY
        },
        ..PORTABLE
    };
    assert!(KernelCatalog::new(DUPLICATE.iter().copied()).is_err());
    for cell in [&UPPERCASE, &NO_PHASE, &ZERO_LANES, &EMPTY_DIMS] {
        assert!(KernelCatalog::new([cell]).is_err(), "{:?}", cell.id);
    }
}

#[test]
fn selections_report_every_declared_point_with_alternatives_only() -> Result<()> {
    let selections = catalog()?.selections(&target(BLACKWELL));
    let points: Vec<_> = selections
        .iter()
        .map(|s| (s.phase.as_str(), s.profile.as_str()))
        .collect();
    assert_eq!(
        points,
        [
            ("prefill", "bf16"),
            ("decode", "bf16"),
            ("verify", "bf16"),
            ("draft", "bf16"),
            ("encoder", "bf16"),
            ("prefill", "canonical-f32"),
            ("decode", "canonical-f32"),
            ("verify", "canonical-f32"),
            ("draft", "canonical-f32"),
            ("encoder", "canonical-f32"),
        ]
    );
    let prefill = &selections[0];
    assert_eq!(prefill.cell.as_deref(), Some("attention.portable"));
    assert_eq!(prefill.framework.as_deref(), Some("aot"));
    assert_eq!(
        prefill.rejected,
        ["attention.prefill.specialized: built for sm_90 only (got sm_120)"]
    );
    assert_eq!(selections[1].rejected, Vec::<String>::new());
    Ok(())
}

#[test]
fn compatibility_summary_projects_ranked_cells() {
    let ranked = [&SPECIALIZED_PREFILL, &PORTABLE];
    let active = KernelCompatibilityEntry::from_cells("prefill", "bf16", &ranked, &target(HOPPER));
    assert_eq!(active.status, KernelTierStatus::Active);
    assert_eq!(active.variant, "specialized prefill");
    assert_eq!(active.reason, None);
    let fallback =
        KernelCompatibilityEntry::from_cells("prefill", "bf16", &ranked, &target(BLACKWELL));
    assert_eq!(fallback.status, KernelTierStatus::Fallback);
    assert_eq!(fallback.variant, "portable split-kv");
    assert_eq!(
        fallback.reason.as_deref(),
        Some("built for sm_90 only (got sm_120)")
    );
    let old = CellTarget::cuda_architecture(ComputeCapability::new(7, 5));
    let unsupported = KernelCompatibilityEntry::from_cells("prefill", "bf16", &ranked, &old);
    assert_eq!(unsupported.status, KernelTierStatus::Unsupported);
    assert_eq!(unsupported.variant, "unsupported");
}
