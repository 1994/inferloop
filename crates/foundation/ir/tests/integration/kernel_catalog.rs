use infer_core::{DeviceId, Error, Result};
use infer_ir::kernel_catalog::{
    ArtifactSet, AttentionConstraints, AttentionGeometry, CellFamily, CellGeometry, CellId,
    CellRequirements, CellScenario, CellSource, CellTarget, CudaCellRequirements, CudaTarget,
    CudaTargets, DimSet, KernelCatalog, KernelCell, KernelFramework, MeasuredEvidence,
    MetalCellRequirements, MetalTarget, NumericProfile, Phase, Phases, ProjectionGeometry,
    Rejection, SelectionGroup, TargetDevice,
};
use infer_ir::{
    CapabilityRequirements, CompiledOp, ComputeCapability, DType, DeviceBackend,
    DeviceCapabilities, KernelCompatibilityEntry, KernelTierStatus, KvCacheEncoding,
    MetalCapabilities, SpeculationCapability, VendorLib, VendorLibAvailability,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::slice::from_ref;

const ATTENTION: CellFamily = CellFamily::ATTENTION;
const AMPERE: ComputeCapability = ComputeCapability::new(8, 0);
const HOPPER: ComputeCapability = ComputeCapability::new(9, 0);
const BLACKWELL: ComputeCapability = ComputeCapability::new(12, 0);
const SPECIALIZED: &str = "specialized-prefill";
const DRIVER: u32 = 12_040;
const BF16: &[NumericProfile] = &[NumericProfile::BF16];
const ALL_KV: &[KvCacheEncoding] = &[
    KvCacheEncoding::F32,
    KvCacheEncoding::Bf16,
    KvCacheEncoding::Fp8E4m3,
];
const PORTABLE_REQUIREMENTS: CellRequirements =
    CellRequirements::Cuda(CudaCellRequirements::portable(AMPERE, DRIVER));

/// An architecture-specialized prefill: Hopper only, FP8 KV only, head dims up to 256, full
/// attention only.
const SPECIALIZED_PREFILL: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.specialized"),
    ATTENTION,
    KernelFramework::FlashInfer,
    "specialized prefill",
    CellRequirements::Cuda(CudaCellRequirements::specialized(HOPPER, DRIVER)),
)
.serves(Phases::of(&[Phase::Prefill]), BF16)
.reads_kv(&[KvCacheEncoding::Fp8E4m3])
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(256),
    lanes: DimSet::MultipleOf(64),
    page_tokens: DimSet::OneOf(&[16, 32, 64]),
    sliding_window: false,
    ..CellGeometry::ANY
})
.loads(SPECIALIZED);

/// A portable implementation of the same contract that covers every phase and KV encoding.
const PORTABLE: KernelCell = KernelCell::new(
    CellId::new("attention.portable"),
    ATTENTION,
    KernelFramework::Aot,
    "portable split-kv",
    PORTABLE_REQUIREMENTS,
)
.serves(Phases::ALL, BF16)
.reads_kv(ALL_KV);

/// A cell of another numeric contract, never a substitute for `bf16`.
const HALF: KernelCell = KernelCell::new(
    CellId::new("attention.half"),
    ATTENTION,
    KernelFramework::Aot,
    "portable fp16",
    PORTABLE_REQUIREMENTS,
)
.serves(Phases::ALL, &[NumericProfile::FP16])
.reads_kv(ALL_KV);

static CELLS: &[&KernelCell] = &[&SPECIALIZED_PREFILL, &PORTABLE, &HALF];

fn catalog() -> Result<KernelCatalog> {
    KernelCatalog::new(CELLS.iter().copied())
}

fn target(capability: ComputeCapability) -> CellTarget {
    CellTarget {
        device: TargetDevice::Cuda(CudaTarget {
            capability,
            driver_api: Some(13_000),
            libraries: VendorLibAvailability::all(),
        }),
        artifacts: ArtifactSet::Present(BTreeSet::from([SPECIALIZED])),
    }
}

const fn prefill(head_dim: usize, kv: KvCacheEncoding) -> CellScenario {
    CellScenario {
        family: ATTENTION,
        phase: Phase::Prefill,
        profile: NumericProfile::BF16,
        kv: Some(kv),
        attention: Some(AttentionGeometry {
            query_heads: 8,
            kv_heads: 2,
            head_dim,
            lanes: Some(128),
            page_tokens: Some(32),
            window: None,
        }),
        projection: None,
    }
}

const fn sliding(mut scenario: CellScenario, window: usize) -> CellScenario {
    if let Some(attention) = scenario.attention.as_mut() {
        attention.window = NonZeroUsize::new(window);
    }
    scenario
}

#[test]
fn different_devices_resolve_one_scenario_to_different_cells() -> Result<()> {
    let catalog = catalog()?;
    let scenario = prefill(128, KvCacheEncoding::Fp8E4m3);
    let hopper = catalog.resolve(&scenario, &target(HOPPER))?;
    assert_eq!(hopper.cell.id(), SPECIALIZED_PREFILL.id());
    let blackwell = catalog.resolve(&scenario, &target(BLACKWELL))?;
    assert_eq!(blackwell.cell.id(), PORTABLE.id());
    let specialized = &blackwell.rejected[0];
    assert_eq!(specialized.cell, SPECIALIZED_PREFILL.id());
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
        (
            sliding(prefill(128, KvCacheEncoding::Fp8E4m3), 1024),
            Rejection::SlidingWindow(1024),
        ),
    ] {
        let resolution = catalog.resolve(&scenario, &hopper)?;
        assert_eq!(resolution.cell.id(), PORTABLE.id());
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
    assert_eq!(resolution.cell.id(), PORTABLE.id());
    assert_eq!(
        resolution.rejected[0].reasons,
        vec![Rejection::Artifact(SPECIALIZED)]
    );
    let cublas = KernelCell::new(
        CellId::new("attention.vendor"),
        ATTENTION,
        KernelFramework::CublasLt,
        "vendor attention",
        CellRequirements::Cuda(
            CudaCellRequirements::portable(AMPERE, DRIVER).calls(VendorLib::CublasLt),
        ),
    )
    .serves(Phases::ALL, BF16);
    let without_lt = CellTarget {
        device: TargetDevice::Cuda(CudaTarget {
            capability: HOPPER,
            driver_api: Some(12_000),
            libraries: VendorLibAvailability {
                cublas: true,
                cublas_lt: false,
            },
        }),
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
        profile: NumericProfile::FP8_CHANNEL,
        ..prefill(128, KvCacheEncoding::Fp8E4m3)
    };
    let error = catalog
        .resolve(&scenario, &target(HOPPER))
        .expect_err("no fp8-channel cell");
    let message = error.to_string();
    assert!(
        message.contains("no attention cell for prefill fp8-channel"),
        "{message}"
    );
    assert!(
        message.contains("attention.half (does not implement fp8-channel)"),
        "{message}"
    );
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
    const fn portable(id: &'static str) -> KernelCell {
        KernelCell::new(
            CellId::new(id),
            ATTENTION,
            KernelFramework::Aot,
            "portable",
            PORTABLE_REQUIREMENTS,
        )
    }
    static DUPLICATE: &[&KernelCell] = &[&PORTABLE, &PORTABLE];
    static UPPERCASE: KernelCell = portable("Attention.Portable").serves(Phases::ALL, BF16);
    static SERVES_NOTHING: KernelCell = portable("attention.idle");
    static NO_PROFILE: KernelCell = portable("attention.no_profile").serves(Phases::ALL, &[]);
    static ZERO_LANES: KernelCell = portable("attention.zero_lanes")
        .serves(Phases::ALL, BF16)
        .accepts(CellGeometry {
            lanes: DimSet::MultipleOf(0),
            ..CellGeometry::ANY
        });
    static EMPTY_DIMS: KernelCell = portable("attention.empty_dims")
        .serves(Phases::ALL, BF16)
        .accepts(CellGeometry {
            head_dims: DimSet::OneOf(&[]),
            ..CellGeometry::ANY
        });
    static ZERO_BOUND: KernelCell = portable("attention.zero_bound")
        .serves(Phases::ALL, BF16)
        .accepts(CellGeometry {
            head_dims: DimSet::UpTo(0),
            ..CellGeometry::ANY
        });
    static ZERO_MEMBER: KernelCell = portable("attention.zero_member")
        .serves(Phases::ALL, BF16)
        .accepts(CellGeometry {
            page_tokens: DimSet::OneOf(&[0]),
            ..CellGeometry::ANY
        });
    static EMPTY_ARTIFACT: KernelCell = portable("attention.empty_artifact")
        .serves(Phases::ALL, BF16)
        .loads("");
    static EMPTY_KV_LIMIT: KernelCell = portable("attention.empty_kv_limit")
        .serves(Phases::ALL, BF16)
        .reads_kv(ALL_KV)
        .limits_kv(KvCacheEncoding::Bf16, DimSet::UpTo(0));
    static UNREAD_KV_LIMIT: KernelCell = portable("attention.unread_kv_limit")
        .serves(Phases::ALL, BF16)
        .reads_kv(ALL_KV)
        .limits_kv(KvCacheEncoding::NvFp4, DimSet::UpTo(256));
    assert!(KernelCatalog::new(DUPLICATE.iter().copied()).is_err());
    for cell in [
        &UPPERCASE,
        &SERVES_NOTHING,
        &NO_PROFILE,
        &ZERO_LANES,
        &EMPTY_DIMS,
        &ZERO_BOUND,
        &ZERO_MEMBER,
        &EMPTY_ARTIFACT,
        &EMPTY_KV_LIMIT,
        &UNREAD_KV_LIMIT,
    ] {
        assert!(KernelCatalog::new([cell]).is_err(), "{:?}", cell.id());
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
            ("prefill", "fp16"),
            ("decode", "fp16"),
            ("verify", "fp16"),
            ("draft", "fp16"),
            ("encoder", "fp16"),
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

#[test]
fn no_dimension_set_holds_zero() {
    for set in [
        DimSet::Any,
        DimSet::UpTo(8),
        DimSet::OneOf(&[0, 8]),
        DimSet::MultipleOf(8),
    ] {
        assert!(!set.contains(0), "{set:?}");
        assert!(set.contains(8), "{set:?}");
    }
}

/// A query-group bound admits only shapes whose query heads split evenly over the KV heads
/// into a group within the bound; an uneven split or zero KV heads is never accepted.
#[test]
fn query_groups_must_split_evenly_within_the_bound() {
    let grouped = CellGeometry {
        query_group: DimSet::UpTo(4),
        ..CellGeometry::ANY
    };
    let shape = |query_heads, kv_heads| AttentionGeometry {
        query_heads,
        kv_heads,
        head_dim: 128,
        lanes: Some(1),
        page_tokens: None,
        window: None,
    };
    assert!(grouped.accepts(&shape(8, 2)));
    assert!(!grouped.accepts(&shape(16, 2)));
    for uneven in [shape(6, 4), shape(4, 0)] {
        assert!(!grouped.accepts(&uneven));
        assert!(!CellGeometry::ANY.accepts(&uneven));
    }
}

#[test]
fn a_selection_group_round_trips_and_older_programs_have_none() -> Result<()> {
    let group = SelectionGroup::new(
        CellFamily::ATTENTION,
        Phases::of(&[Phase::Prefill, Phase::Decode]),
        Some(AttentionConstraints {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            window: NonZeroUsize::new(4096),
        }),
    );
    let encoded = serde_json::to_value(&group).map_err(|e| Error::invalid(e.to_string()))?;
    assert_eq!(encoded["family"], "attention");
    assert_eq!(encoded["phases"], serde_json::json!(["prefill", "decode"]));
    let decoded: SelectionGroup =
        serde_json::from_value(encoded).map_err(|e| Error::invalid(e.to_string()))?;
    assert_eq!(decoded, group);
    let unknown = serde_json::json!({ "family": "matrix_magic", "phases": ["prefill"] });
    assert!(serde_json::from_value::<SelectionGroup>(unknown).is_err());
    let older = serde_json::json!({
        "op": {
            "id": 1,
            "operation": "Silu",
            "shape": [4],
            "layer": null,
            "requirements": serde_json::to_value(CapabilityRequirements::default())
                .map_err(|e| Error::invalid(e.to_string()))?,
        },
        "kernel": 1,
    });
    let op: CompiledOp =
        serde_json::from_value(older).map_err(|e| Error::invalid(e.to_string()))?;
    assert_eq!(op.selection, None);
    Ok(())
}

#[test]
fn proof_needs_a_runnable_cell_for_every_phase() -> Result<()> {
    let catalog = KernelCatalog::new([&PORTABLE_PREFILL_ONLY])?;
    let prefill = SelectionGroup::new(CellFamily::ATTENTION, Phases::of(&[Phase::Prefill]), None);
    catalog.prove(&prefill, &CellTarget::cuda_architecture(AMPERE))?;
    let decode = SelectionGroup::new(
        CellFamily::ATTENTION,
        Phases::of(&[Phase::Prefill, Phase::Decode]),
        None,
    );
    let error = catalog
        .prove(&decode, &CellTarget::cuda_architecture(AMPERE))
        .err()
        .ok_or_else(|| Error::invariant("decode was proven without a cell"))?;
    assert!(
        error.message.contains("no attention cell for decode"),
        "{error}"
    );
    let empty = SelectionGroup::new(CellFamily::ATTENTION, Phases::of(&[]), None);
    assert!(
        catalog
            .prove(&empty, &CellTarget::cuda_architecture(AMPERE))
            .is_err()
    );
    let no_phase = serde_json::json!({ "family": "attention", "phases": [] });
    assert!(serde_json::from_value::<SelectionGroup>(no_phase).is_err());
    assert!(catalog.has_family(CellFamily::ATTENTION));
    assert!(!catalog.has_family(CellFamily::PROJECTION));
    Ok(())
}

static PORTABLE_PREFILL_ONLY: KernelCell = KernelCell::new(
    CellId::new("test.prefill_only"),
    CellFamily::ATTENTION,
    KernelFramework::Aot,
    "prefill only",
    PORTABLE_REQUIREMENTS,
)
.serves(Phases::of(&[Phase::Prefill]), BF16);

#[test]
fn provenance_compares_the_dispatched_cell_with_the_baseline() -> Result<()> {
    let catalog = catalog()?;
    let scenario = prefill(128, KvCacheEncoding::Fp8E4m3);
    let hopper = target(HOPPER);
    // The dispatch prefers the specialized prefill where it runs: that is also the baseline.
    let both: &[&'static KernelCell] = &[&SPECIALIZED_PREFILL, &PORTABLE];
    let chosen = catalog.provenance(both, &scenario, &hopper);
    assert_eq!(
        chosen.map(|run| (run.cell.id(), run.source)),
        Some((SPECIALIZED_PREFILL.id(), CellSource::Baseline))
    );
    // Elsewhere the same rule falls through to the portable cell, which is then the baseline.
    let chosen = catalog.provenance(both, &scenario, &target(BLACKWELL));
    assert_eq!(
        chosen.map(|run| (run.cell.id(), run.source)),
        Some((PORTABLE.id(), CellSource::Baseline))
    );
    // A dispatch that runs the portable cell where the specialized one is eligible chose it.
    let portable = catalog.provenance(&[&PORTABLE], &scenario, &hopper);
    assert_eq!(
        portable.map(|run| (run.cell.id(), run.source)),
        Some((PORTABLE.id(), CellSource::Selected))
    );
    // A cell of another contract is never eligible: the declarations and the dispatch disagree.
    let half = catalog.provenance(&[&HALF], &scenario, &hopper);
    assert_eq!(
        half.map(|run| (run.cell.id(), run.source)),
        Some((HALF.id(), CellSource::Ineligible))
    );
    assert_eq!(catalog.provenance(&[], &scenario, &hopper), None);
    assert_eq!(
        serde_json::to_string(&CellSource::Ineligible).ok(),
        Some(format!("\"{}\"", CellSource::Ineligible.label()))
    );
    Ok(())
}

#[test]
fn metal_requirements_and_backend_mismatches_are_checked() -> Result<()> {
    const METAL_MATRIX: KernelCell = KernelCell::new(
        CellId::new("projection.dense.matrix"),
        CellFamily::PROJECTION,
        KernelFramework::Msl,
        "linear_matrix",
        CellRequirements::Metal(MetalCellRequirements::portable(32).with_simdgroup_matrix()),
    )
    .serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::F32]);
    const METAL_PORTABLE: KernelCell = KernelCell::new(
        CellId::new("projection.dense.vector"),
        CellFamily::PROJECTION,
        KernelFramework::Msl,
        "linear_vector",
        CellRequirements::Metal(MetalCellRequirements::portable(32)),
    )
    .serves(
        Phases::of(&[Phase::Prefill, Phase::Decode]),
        &[NumericProfile::F32],
    );

    let catalog = KernelCatalog::new([&METAL_MATRIX, &METAL_PORTABLE])?;
    let scenario = CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::F32);

    let caps = DeviceCapabilities {
        backend: DeviceBackend::Metal(MetalCapabilities { simd_width: 32 }),
        device: DeviceId::ONE,
        compute_dtypes: vec![DType::F32],
        memory_bytes: 1024,
        unified_memory: true,
        profiling: true,
        speculation: SpeculationCapability::default(),
    };
    let from_caps = CellTarget::from_capabilities(&caps);
    assert_eq!(
        from_caps,
        Some(CellTarget {
            device: TargetDevice::Metal(MetalTarget {
                simd_width: 32,
                simdgroup_matrix: true,
            }),
            artifacts: ArtifactSet::Assumed,
        })
    );
    let Some(apple) = from_caps else {
        return Err(Error::invariant("missing metal cell target"));
    };
    assert_eq!(
        catalog.resolve(&scenario, &apple)?.cell.id(),
        METAL_MATRIX.id()
    );

    let no_matrix = CellTarget::metal(32, false);
    let fallback = catalog.resolve(&scenario, &no_matrix)?;
    assert_eq!(fallback.cell.id(), METAL_PORTABLE.id());
    assert_eq!(
        fallback.rejected[0].reasons,
        vec![Rejection::SimdgroupMatrix]
    );
    assert_eq!(
        fallback.rejected[0].reasons[0].to_string(),
        "simdgroup_matrix unavailable"
    );

    let narrow = CellTarget::metal(16, false);
    assert_eq!(
        METAL_MATRIX.device_rejections(&narrow),
        vec![
            Rejection::SimdWidth {
                required: 32,
                found: 16,
            },
            Rejection::SimdgroupMatrix,
        ]
    );
    assert_eq!(
        METAL_MATRIX.device_rejections(&target(HOPPER)),
        vec![Rejection::BackendMismatch]
    );
    assert_eq!(
        PORTABLE.device_rejections(&apple),
        vec![Rejection::BackendMismatch]
    );
    assert_eq!(
        Rejection::BackendMismatch.to_string(),
        "cell targets a different backend"
    );
    assert_eq!(KernelFramework::Msl.label(), "msl");
    Ok(())
}

const NARROW_PROBE: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.narrow_probe"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "narrow probe",
    PORTABLE_REQUIREMENTS,
)
.serves(Phases::of(&[Phase::Prefill]), BF16)
.accepts(CellGeometry {
    lanes: DimSet::AtLeast(9),
    outputs: DimSet::Range { min: 1, max: 64 },
    columns: DimSet::MultipleOf(8),
    ..CellGeometry::ANY
});

const GENERAL_PROBE: KernelCell = KernelCell::new(
    CellId::new("projection.bf16.general_probe"),
    CellFamily::PROJECTION,
    KernelFramework::Aot,
    "general probe",
    PORTABLE_REQUIREMENTS,
)
.serves(Phases::of(&[Phase::Prefill]), BF16);

#[test]
fn dim_set_bounds_and_projection_geometry_filter_cells_and_classify_provenance() -> Result<()> {
    static BAD_AT_LEAST: KernelCell = KernelCell::new(
        CellId::new("projection.bad.at_least"),
        CellFamily::PROJECTION,
        KernelFramework::Aot,
        "bad at least",
        PORTABLE_REQUIREMENTS,
    )
    .serves(Phases::of(&[Phase::Prefill]), BF16)
    .accepts(CellGeometry {
        lanes: DimSet::AtLeast(0),
        ..CellGeometry::ANY
    });
    static BAD_RANGE: KernelCell = KernelCell::new(
        CellId::new("projection.bad.range"),
        CellFamily::PROJECTION,
        KernelFramework::Aot,
        "bad range",
        PORTABLE_REQUIREMENTS,
    )
    .serves(Phases::of(&[Phase::Prefill]), BF16)
    .accepts(CellGeometry {
        outputs: DimSet::Range { min: 16, max: 8 },
        ..CellGeometry::ANY
    });

    assert!(KernelCatalog::new([&BAD_AT_LEAST]).is_err());
    assert!(KernelCatalog::new([&BAD_RANGE]).is_err());
    assert!(!DimSet::AtLeast(9).contains(0));
    assert!(!DimSet::AtLeast(9).contains(8));
    assert!(DimSet::AtLeast(9).contains(9));
    assert!(!DimSet::Range { min: 2, max: 8 }.contains(1));
    assert!(DimSet::Range { min: 2, max: 8 }.contains(8));
    assert!(!DimSet::Range { min: 2, max: 8 }.contains(9));

    let catalog = KernelCatalog::new([&NARROW_PROBE, &GENERAL_PROBE])?;
    assert_eq!(catalog.by_id(NARROW_PROBE.id()), Some(&NARROW_PROBE));
    assert_eq!(catalog.by_id(HALF.id()), None);

    let hopper = target(HOPPER);
    let fits = CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16)
        .with_projection(ProjectionGeometry {
            rows: 64,
            outputs: 32,
            columns: 128,
        });
    assert_eq!(
        catalog.eligible(&fits, &hopper),
        vec![&NARROW_PROBE, &GENERAL_PROBE]
    );
    assert_eq!(
        catalog.classify(&NARROW_PROBE, &fits, &hopper).source,
        CellSource::Baseline
    );
    assert_eq!(
        catalog.classify(&GENERAL_PROBE, &fits, &hopper).source,
        CellSource::Selected
    );

    let rejected = CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16)
        .with_projection(ProjectionGeometry {
            rows: 4,
            outputs: 128,
            columns: 12,
        });
    assert_eq!(
        NARROW_PROBE.scenario_rejections(&rejected),
        vec![
            Rejection::Lanes(4),
            Rejection::Outputs(128),
            Rejection::Columns(12),
        ]
    );
    assert_eq!(
        Rejection::Outputs(128).to_string(),
        "128 output channels not supported"
    );
    assert_eq!(
        Rejection::Columns(12).to_string(),
        "12 input columns not supported"
    );
    assert_eq!(catalog.eligible(&rejected, &hopper), vec![&GENERAL_PROBE]);
    assert_eq!(
        catalog.classify(&NARROW_PROBE, &rejected, &hopper).source,
        CellSource::Ineligible
    );
    assert_eq!(
        catalog.classify(&GENERAL_PROBE, &rejected, &hopper).source,
        CellSource::Baseline
    );
    Ok(())
}

#[test]
fn evidence_wins_after_hard_constraints_and_invalidates_on_digest_change() -> Result<()> {
    let catalog = catalog()?;
    let scenario = prefill(128, KvCacheEncoding::Fp8E4m3);
    let mut hopper = CellTarget {
        device: TargetDevice::Cuda(CudaTarget {
            capability: HOPPER,
            driver_api: Some(13_000),
            libraries: VendorLibAvailability::all(),
        }),
        artifacts: ArtifactSet::Digested(BTreeMap::from([
            (SPECIALIZED, "digest-v1".to_owned()),
            (PORTABLE.id().as_str(), "portable-v1".to_owned()),
        ])),
    };

    // Baseline without evidence picks declaration order (SPECIALIZED_PREFILL).
    let baseline = catalog.resolve_with_evidence(&scenario, &hopper, &[])?;
    assert_eq!(baseline.cell.id(), SPECIALIZED_PREFILL.id());
    assert_eq!(baseline.source, CellSource::Baseline);

    // Fresh evidence promotes PORTABLE over declaration order.
    let portable_ev = MeasuredEvidence::for_cell(&PORTABLE, &hopper)
        .ok_or_else(|| Error::invariant("portable evidence"))?;
    let promoted = catalog.resolve_with_evidence(&scenario, &hopper, from_ref(&portable_ev))?;
    assert_eq!(promoted.cell.id(), PORTABLE.id());
    assert_eq!(promoted.source, CellSource::Selected);
    assert_eq!(promoted.provenance().source, CellSource::Selected);

    // Evidence naming an ineligible cell (wrong numeric profile) is ignored.
    let wrong_contract = MeasuredEvidence::new(HALF.id(), None);
    let kept = catalog.resolve_with_evidence(&scenario, &hopper, &[wrong_contract])?;
    assert_eq!(kept.cell.id(), SPECIALIZED_PREFILL.id());
    assert_eq!(kept.source, CellSource::Baseline);

    // Changing the kernel/artifact digest invalidates stale evidence back to declaration order.
    let stale_portable = MeasuredEvidence::new(PORTABLE.id(), Some("portable-old".to_owned()));
    let fell_back = catalog.resolve_with_evidence(&scenario, &hopper, &[stale_portable])?;
    assert_eq!(fell_back.cell.id(), SPECIALIZED_PREFILL.id());
    assert_eq!(fell_back.source, CellSource::Baseline);

    // Artifact-backed evidence requires a matching digest on target.
    let specialized_ev = MeasuredEvidence::for_cell(&SPECIALIZED_PREFILL, &hopper)
        .ok_or_else(|| Error::invariant("specialized evidence"))?;
    assert!(specialized_ev.is_fresh_for(&SPECIALIZED_PREFILL, &hopper));
    assert!(
        !MeasuredEvidence::new(SPECIALIZED_PREFILL.id(), None)
            .is_fresh_for(&SPECIALIZED_PREFILL, &hopper)
    );
    assert!(MeasuredEvidence::for_cell(&SPECIALIZED_PREFILL, &target(HOPPER)).is_none());

    // Dropping the artifact from Digested removes it cleanly via retain.
    hopper.artifacts.retain(|name| name != SPECIALIZED);
    assert!(!hopper.artifacts.contains(SPECIALIZED));
    assert!(!specialized_ev.is_fresh_for(&SPECIALIZED_PREFILL, &hopper));
    let after_drop = catalog.resolve_with_evidence(&scenario, &hopper, &[specialized_ev])?;
    assert_eq!(after_drop.cell.id(), PORTABLE.id());
    assert_eq!(after_drop.source, CellSource::Baseline);
    Ok(())
}

#[test]
fn selection_group_builds_scenario_and_validates_constraints() -> Result<()> {
    let catalog = catalog()?;
    let group = SelectionGroup::new(
        CellFamily::ATTENTION,
        Phases::of(&[Phase::Prefill, Phase::Decode]),
        Some(AttentionConstraints {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 128,
            window: None,
        }),
    );
    let mut scenario = group.scenario(Phase::Prefill, NumericProfile::BF16);
    scenario = scenario.with_kv(KvCacheEncoding::Fp8E4m3);
    if let Some(attention) = scenario.attention.as_mut() {
        attention.lanes = Some(128);
        attention.page_tokens = Some(32);
    }
    let resolved = catalog.resolve_group(&group, &scenario, &target(HOPPER), &[])?;
    assert_eq!(resolved.cell.id(), SPECIALIZED_PREFILL.id());

    // Family or fixed attention constraint mismatch is rejected explicitly.
    let wrong_family =
        CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16);
    assert!(
        catalog
            .resolve_group(&group, &wrong_family, &target(HOPPER), &[])
            .is_err()
    );
    let wrong_dim = prefill(256, KvCacheEncoding::Fp8E4m3);
    assert!(
        catalog
            .resolve_group(&group, &wrong_dim, &target(HOPPER), &[])
            .is_err()
    );
    Ok(())
}
