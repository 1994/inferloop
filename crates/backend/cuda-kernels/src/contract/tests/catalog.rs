use crate::contract::attention::{STACKED_LANE_ROWS, VERIFY_LANES};
use crate::contract::catalog::{
    ATTENTION_DECODE_LANES, ATTENTION_DECODE_LANES_STACKED, ATTENTION_DECODE_SINGLE_BLOCK,
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
    ATTENTION_PREFILL_FA3_FP8, ATTENTION_PREFILL_FA3_GATHERED, ATTENTION_PREFILL_FA3_WIDE,
    ATTENTION_PREFILL_FLASHINFER_BF16, ATTENTION_PREFILL_FLASHINFER_F16, ATTENTION_VERIFY_GROUPED,
    ATTENTION_VERIFY_POOLED, CANONICAL_MAX_HEAD_DIM, CELLS, CUTLASS_FMHA_ARTIFACT,
    CUTLASS_FMHA_SM90A_DIM_PAIRS, ENCODER_ATTENTION_CUTLASS, ENCODER_ATTENTION_NATIVE,
    KV_PAGE_TOKENS, PROJECTION_BF16_CUBLAS, PROJECTION_BF16_GEMV, PROJECTION_BF16_MMA,
    PROJECTION_BF16_NARROW, PROJECTION_BF16_SKINNY, PROJECTION_FP8_BLOCK_CUBLASLT,
    PROJECTION_FP8_CHANNEL_CUBLASLT, PROJECTION_FP8_GEMV_NATIVE, PROJECTION_GROUPED_INT_GEMV,
    PROJECTION_GROUPED_INT_ROWS, PROJECTION_NVFP4_LEGACY_SPLIT, QSA_HEAD_DIM, QSA_MAX_QUERY_GROUP,
    SPARSE_ATTENTION_FLASHINFER_QSA, SPARSE_ATTENTION_PAGED, catalog,
};
use crate::contract::encoder::ENCODER_ATTN_BR;
use crate::contract::target::{Arch, COMPATIBILITY, CompatibilityRow};
use infer_core::Result;
use infer_ir::kernel_catalog::{
    ArtifactSet, AttentionConstraints, AttentionGeometry, CellFamily, CellScenario, CellTarget,
    CudaTarget, KernelCatalog, KernelCell, NumericProfile, Phase, Phases, ProjectionGeometry,
    Rejection, ScratchPlan, ScratchShape, SelectionGroup, SparseScratchShape, TargetDevice,
};
use infer_ir::{
    ComputeCapability, KernelCompatibilityEntry, KernelTierStatus, KvCacheEncoding,
    VendorLibAvailability,
};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

#[test]
fn declarations_form_a_valid_catalog() -> Result<()> {
    assert_eq!(catalog()?.cells().len(), CELLS.len());
    Ok(())
}

/// Every choice point is summarized: each (phase, profile) a cell serves is served by a
/// summarized cell of the same family, or by a declared profile variant that shares its row.
/// The summary cannot silently omit a point.
#[test]
fn compatibility_summary_covers_the_catalog() {
    let known: Vec<_> = COMPATIBILITY
        .iter()
        .filter_map(|row| match row {
            CompatibilityRow::Cells { cells, .. } => Some(cells.iter().copied()),
            CompatibilityRow::Feature(_) => None,
        })
        .flatten()
        .chain([&ATTENTION_PREFILL_FLASHINFER_F16])
        .collect();
    for cell in CELLS {
        for phase in cell.phases().iter() {
            for profile in cell.profiles() {
                let covered = known.iter().any(|known| {
                    known.family() == cell.family()
                        && known.phases().contains(phase)
                        && known.profiles().contains(profile)
                });
                assert!(
                    covered,
                    "{} ({phase:?}, {}) is missing from the compatibility summary",
                    cell.id().as_str(),
                    profile.as_str()
                );
            }
        }
    }
    assert_eq!(
        ATTENTION_PREFILL_FLASHINFER_F16.geometry(),
        ATTENTION_PREFILL_FLASHINFER_BF16.geometry()
    );
}

/// The summary's active or fallback path is the cell baseline resolution picks for the same
/// point, on every architecture, driver and vendor-library combination. A row whose first cell
/// does not lead its point (a row-band variant such as the narrow prompt layout, which the host
/// picks by prompt width) summarizes that variant alone and is skipped.
#[test]
fn compatibility_summary_agrees_with_baseline_resolution() -> Result<()> {
    let catalog = catalog()?;
    let architectures = [(7, 5), (8, 0), (8, 9), (9, 0), (10, 0), (12, 0), (13, 0)];
    let drivers = [11_080, 12_000, 12_040, 12_080, 13_020];
    let libraries = [(true, true), (true, false), (false, true), (false, false)];
    for (major, minor) in architectures {
        let arch = Arch::from_sm(major, minor);
        for driver_api in drivers {
            for (cublas, cublas_lt) in libraries {
                let libs = VendorLibAvailability { cublas, cublas_lt };
                let target = CellTarget {
                    device: TargetDevice::Cuda(CudaTarget {
                        capability: arch.capability(),
                        driver_api: Some(driver_api),
                        libraries: libs,
                    }),
                    artifacts: ArtifactSet::Assumed,
                };
                let entries = arch.resolve_compatibility(driver_api, libs);
                for (row, entry) in COMPATIBILITY.iter().zip(&entries) {
                    let CompatibilityRow::Cells { cells, .. } = row else {
                        continue;
                    };
                    let first = cells[0];
                    for phase in first.phases().iter() {
                        for &profile in first.profiles() {
                            check_summarized_point(&catalog, &target, entry, first, phase, profile);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Every cell the summary lists is a registered catalog cell.
#[test]
fn every_summarized_cell_is_registered() -> Result<()> {
    let catalog = catalog()?;
    for row in COMPATIBILITY {
        if let CompatibilityRow::Cells { cells, .. } = row {
            for cell in *cells {
                assert!(
                    catalog.cells().iter().any(|known| known.id() == cell.id()),
                    "{} is summarized but not in CELLS",
                    cell.id().as_str()
                );
            }
        }
    }
    Ok(())
}

/// The summary's status for `entry` agrees with resolving `first`'s `(phase, profile)` point,
/// unless another cell leads that point.
fn check_summarized_point(
    catalog: &KernelCatalog,
    target: &CellTarget,
    entry: &KernelCompatibilityEntry,
    first: &KernelCell,
    phase: Phase,
    profile: NumericProfile,
) {
    let scenario = CellScenario::new(first.family(), phase, profile);
    let leads = catalog.cells().iter().find(|cell| {
        cell.family() == first.family()
            && cell.phases().contains(phase)
            && cell.profiles().contains(&profile)
    });
    if leads.map(|cell| cell.id()) != Some(first.id()) {
        return;
    }
    let resolved = catalog.resolve(&scenario, target).ok();
    let point = format!("{} {phase:?} {profile:?} on {target:?}", entry.family);
    match entry.status {
        KernelTierStatus::Unsupported => assert!(resolved.is_none(), "{point}"),
        KernelTierStatus::Active | KernelTierStatus::Fallback => assert_eq!(
            resolved.map(|r| r.cell.label()),
            Some(entry.variant.as_str()),
            "{point}"
        ),
    }
}

/// The decode GEMV reads both FP8 weight contracts, so both resolve to it rather than to an
/// unsupported point.
#[test]
fn decode_gemv_serves_block_and_channel_fp8_weights() -> Result<()> {
    let catalog = catalog()?;
    let target = CellTarget::cuda_architecture(Arch::from_sm(9, 0).capability());
    for profile in [NumericProfile::FP8_BLOCK_128, NumericProfile::FP8_CHANNEL] {
        let scenario = CellScenario::new(CellFamily::PROJECTION, Phase::Decode, profile);
        assert_eq!(
            catalog.resolve(&scenario, &target)?.cell.id(),
            PROJECTION_FP8_GEMV_NATIVE.id(),
            "{profile:?}"
        );
    }
    Ok(())
}

/// A paged attention point on an `sm_80` device.
fn attention_point(
    phase: Phase,
    profile: NumericProfile,
    kv: KvCacheEncoding,
    shape: AttentionGeometry,
) -> (CellScenario, CellTarget) {
    let scenario = CellScenario::new(CellFamily::ATTENTION, phase, profile)
        .with_kv(kv)
        .with_attention(shape);
    (
        scenario,
        CellTarget::cuda_architecture(Arch::from_sm(8, 0).capability()),
    )
}

const fn shape(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    lanes: usize,
) -> AttentionGeometry {
    AttentionGeometry {
        query_heads,
        kv_heads,
        head_dim,
        lanes: Some(lanes),
        page_tokens: Some(KV_PAGE_TOKENS),
        window: None,
    }
}

/// Paged decode reads every paged KV encoding, in both activation profiles, up to the
/// canonical head width.
#[test]
fn paged_decode_resolves_every_kv_encoding_up_to_the_canonical_width() -> Result<()> {
    let catalog = catalog()?;
    for profile in [NumericProfile::BF16, NumericProfile::FP16] {
        for kv in [
            KvCacheEncoding::F32,
            KvCacheEncoding::F16,
            KvCacheEncoding::Bf16,
            KvCacheEncoding::Fp8E4m3,
        ] {
            let (scenario, target) =
                attention_point(Phase::Decode, profile, kv, shape(16, 2, 256, 1));
            assert_eq!(
                catalog.resolve(&scenario, &target)?.cell.id(),
                ATTENTION_DECODE_SPLIT_KV.id(),
                "{profile:?} {kv:?}"
            );
        }
    }
    let too_wide = shape(16, 2, CANONICAL_MAX_HEAD_DIM + 1, 1);
    let (scenario, target) = attention_point(
        Phase::Decode,
        NumericProfile::BF16,
        KvCacheEncoding::Bf16,
        too_wide,
    );
    assert!(catalog.resolve(&scenario, &target).is_err());
    Ok(())
}

/// Grouped verify takes exactly the verify lane count, and only query groups that fit one
/// lane's rows of the stacked scratch; anything else is a named rejection, not another kernel.
#[test]
fn grouped_verify_rejects_other_lane_counts_and_oversized_query_groups() -> Result<()> {
    let catalog = catalog()?;
    let fits = shape(STACKED_LANE_ROWS * 2, 2, 128, VERIFY_LANES);
    let (scenario, target) = attention_point(
        Phase::Verify,
        NumericProfile::FP16,
        KvCacheEncoding::Bf16,
        fits,
    );
    assert_eq!(
        catalog.resolve(&scenario, &target)?.cell.id(),
        ATTENTION_VERIFY_GROUPED.id()
    );
    let rejected = |shape: AttentionGeometry| {
        let (scenario, target) = attention_point(
            Phase::Verify,
            NumericProfile::BF16,
            KvCacheEncoding::Bf16,
            shape,
        );
        assert!(catalog.resolve(&scenario, &target).is_err());
        ATTENTION_VERIFY_GROUPED.scenario_rejections(&scenario)
    };
    for lanes in [1, VERIFY_LANES + 1] {
        assert_eq!(rejected(shape(8, 2, 128, lanes)), [Rejection::Lanes(lanes)]);
    }
    let wide_group = shape(STACKED_LANE_ROWS * 2 + 2, 1, 128, VERIFY_LANES);
    assert_eq!(
        rejected(wide_group),
        [Rejection::QueryGroup {
            query_heads: STACKED_LANE_ROWS * 2 + 2,
            kv_heads: 1
        }]
    );
    Ok(())
}

fn encoder_attention(
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
) -> CellScenario {
    CellScenario::new(
        CellFamily::ENCODER_ATTENTION,
        Phase::Encoder,
        NumericProfile::BF16,
    )
    .with_attention(AttentionGeometry {
        query_heads,
        kv_heads,
        head_dim,
        lanes: Some(ENCODER_ATTN_BR),
        page_tokens: None,
        window: NonZeroUsize::new(window),
    })
}

/// The native tiles stay the baseline for every encoder attention shape; CUTLASS is a measured
/// alternative only at full attention with `head_dim` 64, and only where its artifact is built.
#[test]
fn encoder_attention_offers_cutlass_only_inside_its_declared_geometry() -> Result<()> {
    let catalog = catalog()?;
    let ampere = CellTarget::cuda_architecture(Arch::from_sm(8, 0).capability());
    for (q, kv) in [(16, 16), (16, 4)] {
        let scenario = encoder_attention(q, kv, 64, 0);
        assert_eq!(
            catalog.resolve(&scenario, &ampere)?.cell.id(),
            ENCODER_ATTENTION_NATIVE.id()
        );
        assert_eq!(ENCODER_ATTENTION_CUTLASS.scenario_rejections(&scenario), []);
    }
    assert_eq!(
        ENCODER_ATTENTION_CUTLASS.scenario_rejections(&encoder_attention(8, 1, 256, 0)),
        [Rejection::HeadDim(256)]
    );
    assert_eq!(
        ENCODER_ATTENTION_CUTLASS.scenario_rejections(&encoder_attention(8, 1, 64, 512)),
        [Rejection::SlidingWindow(512)]
    );
    assert_eq!(
        ENCODER_ATTENTION_NATIVE.scenario_rejections(&encoder_attention(8, 1, 256, 512)),
        []
    );
    let without_artifact = CellTarget {
        artifacts: ArtifactSet::Present(BTreeSet::new()),
        ..ampere
    };
    assert_eq!(
        ENCODER_ATTENTION_CUTLASS.device_rejections(&without_artifact),
        [Rejection::Artifact(CUTLASS_FMHA_ARTIFACT)]
    );
    Ok(())
}

/// Attention geometries of the decoder models the engine ships: query heads, KV heads, head dim
/// and sliding window.
const SHIPPED_DECODER_ATTENTION: [(usize, usize, usize, Option<usize>); 4] = [
    (8, 2, 256, None),
    (16, 8, 128, None),
    (24, 8, 128, None),
    (32, 8, 128, Some(2048)),
];

#[test]
fn shipped_geometries_prove_against_the_cuda_catalog() -> Result<()> {
    let catalog = catalog()?;
    let decoder = Phases::of(&[Phase::Prefill, Phase::Decode]);
    for capability in [ComputeCapability::new(8, 0), ComputeCapability::new(12, 0)] {
        let target = CellTarget::cuda_architecture(capability);
        for (query_heads, kv_heads, head_dim, window) in SHIPPED_DECODER_ATTENTION {
            let constraints = AttentionConstraints {
                query_heads,
                kv_heads,
                head_dim,
                window: window.and_then(NonZeroUsize::new),
            };
            let group = SelectionGroup::new(CellFamily::ATTENTION, decoder, Some(constraints));
            catalog.prove(&group, &target)?;
        }
        for (family, phases) in [
            (CellFamily::PROJECTION, decoder),
            (CellFamily::SPARSE_ATTENTION, decoder),
            (CellFamily::ENCODER, Phases::of(&[Phase::Encoder])),
        ] {
            catalog.prove(&SelectionGroup::new(family, phases, None), &target)?;
        }
        for head_dim in [64, 256, 512] {
            let encoder = SelectionGroup::new(
                CellFamily::ENCODER_ATTENTION,
                Phases::of(&[Phase::Encoder]),
                Some(AttentionConstraints {
                    query_heads: 3,
                    kv_heads: 1,
                    head_dim,
                    window: NonZeroUsize::new(512),
                }),
            );
            catalog.prove(&encoder, &target)?;
        }
    }
    // Wider than the canonical kernels: refused when compiled, not when first launched.
    let wide = SelectionGroup::new(
        CellFamily::ATTENTION,
        decoder,
        Some(AttentionConstraints {
            query_heads: 8,
            kv_heads: 2,
            head_dim: CANONICAL_MAX_HEAD_DIM * 2,
            window: None,
        }),
    );
    let target = CellTarget::cuda_architecture(ComputeCapability::new(12, 0));
    assert!(catalog.prove(&wide, &target).is_err());
    Ok(())
}

/// Sparse attention runs `FlashInfer` QSA only at its head width and query-group bound over FP8
/// or BF16 caches; every other cache or shape resolves to the paged sparse kernel.
#[test]
fn sparse_attention_resolves_qsa_within_its_limits_and_paged_otherwise() -> Result<()> {
    let catalog = catalog()?;
    let target = CellTarget::cuda_architecture(Arch::from_sm(8, 0).capability());
    let resolve = |kv, query_heads, head_dim| {
        let scenario = CellScenario::new(
            CellFamily::SPARSE_ATTENTION,
            Phase::Decode,
            NumericProfile::BF16,
        )
        .with_kv(kv)
        .with_attention(AttentionGeometry {
            query_heads,
            kv_heads: 2,
            head_dim,
            lanes: None,
            page_tokens: None,
            window: None,
        });
        catalog
            .resolve(&scenario, &target)
            .map(|resolution| resolution.cell.id())
    };
    assert_eq!(
        resolve(KvCacheEncoding::Fp8E4m3, 32, QSA_HEAD_DIM)?,
        SPARSE_ATTENTION_FLASHINFER_QSA.id()
    );
    assert_eq!(
        resolve(KvCacheEncoding::Bf16, 2 * QSA_MAX_QUERY_GROUP, QSA_HEAD_DIM)?,
        SPARSE_ATTENTION_FLASHINFER_QSA.id()
    );
    for (kv, query_heads, head_dim) in [
        (KvCacheEncoding::F32, 32, QSA_HEAD_DIM),
        (KvCacheEncoding::F16, 32, QSA_HEAD_DIM),
        (KvCacheEncoding::Fp8E4m3, 32, 128),
        (
            KvCacheEncoding::Fp8E4m3,
            2 * QSA_MAX_QUERY_GROUP + 2,
            QSA_HEAD_DIM,
        ),
    ] {
        assert_eq!(
            resolve(kv, query_heads, head_dim)?,
            SPARSE_ATTENTION_PAGED.id(),
            "{kv:?} {query_heads} {head_dim}"
        );
    }
    Ok(())
}

/// Specialized Hopper `sm_90a` FA3 and CUTLASS FMHA cells admit only `sm_90` and quote LSE.
#[test]
fn hopper_fa3_and_cutlass_fmha_cells_specialize_on_sm90_and_quote_lse() -> Result<()> {
    let hopper = CellTarget::cuda_architecture(Arch::Sm90.capability());
    let ampere = CellTarget::cuda_architecture(Arch::Sm80.capability());
    let blackwell = CellTarget::cuda_architecture(Arch::Sm120.capability());
    for cell in [
        &ATTENTION_PREFILL_FA3_BF16,
        &ATTENTION_PREFILL_FA3_FP8,
        &ATTENTION_PREFILL_FA3_WIDE,
        &ATTENTION_PREFILL_FA3_GATHERED,
        &ATTENTION_PREFILL_CUTLASS_FMHA_SM90A,
    ] {
        assert!(cell.runs_on(&hopper), "{} on sm_90", cell.id().as_str());
        assert!(!cell.runs_on(&ampere), "{} on sm_80", cell.id().as_str());
        assert!(
            !cell.runs_on(&blackwell),
            "{} on sm_120",
            cell.id().as_str()
        );
        assert!(
            cell.device_rejections(&ampere)
                .iter()
                .any(|r| matches!(r, Rejection::Architecture { .. })),
            "{} must reject sm_80 by architecture",
            cell.id().as_str()
        );
    }
    assert_eq!(
        CUTLASS_FMHA_SM90A_DIM_PAIRS,
        &[(64, 64), (128, 128), (192, 128)]
    );
    let shape = ScratchShape {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 128,
        lanes: 64,
    };
    let fa2_quote = ATTENTION_PREFILL_FLASHINFER_BF16.scratch().quote(shape)?;
    let fa3_quote = ATTENTION_PREFILL_FA3_BF16.scratch().quote(shape)?;
    // LSE adds 64 * 16 * 4 = 4096 bytes in fixed scratch.
    assert_eq!(fa3_quote.fixed_bytes - fa2_quote.fixed_bytes, 64 * 16 * 4);
    assert_eq!(fa3_quote.per_token_bytes, fa2_quote.per_token_bytes);
    Ok(())
}

/// Single-block decode, lane-batched decode (standard + stacked), and pooled verify cells enforce
/// their lane, query-group, head-dim, KV-encoding, and scratch contracts.
#[test]
fn decode_lane_and_pooled_verify_cells_enforce_geometry_and_scratch() -> Result<()> {
    let catalog = catalog()?;
    let sm80 = CellTarget::cuda_architecture(Arch::Sm80.capability());

    // Single-block decode accepts 1 lane and allocates zero scratch; rejects multi-lane steps.
    let single = CellScenario::new(CellFamily::ATTENTION, Phase::Decode, NumericProfile::BF16)
        .with_kv(KvCacheEncoding::Fp8E4m3)
        .with_attention(shape(8, 2, 128, 1));
    assert_eq!(
        ATTENTION_DECODE_SINGLE_BLOCK.scenario_rejections(&single),
        []
    );
    assert_eq!(
        ATTENTION_DECODE_SINGLE_BLOCK
            .scratch()
            .quote(ScratchShape {
                query_heads: 8,
                kv_heads: 2,
                head_dim: 128,
                lanes: 1,
            })?
            .fixed_bytes,
        0
    );
    let multi = CellScenario::new(CellFamily::ATTENTION, Phase::Decode, NumericProfile::BF16)
        .with_kv(KvCacheEncoding::Fp8E4m3)
        .with_attention(shape(8, 2, 128, 4));
    assert_eq!(
        ATTENTION_DECODE_SINGLE_BLOCK.scenario_rejections(&multi),
        [Rejection::Lanes(4)]
    );
    assert_eq!(ATTENTION_DECODE_LANES.scenario_rejections(&multi), []);
    assert_eq!(
        ATTENTION_DECODE_LANES_STACKED.scenario_rejections(&multi),
        []
    );
    // Stacked lane-batched decode rejects F32 KV and head_dim 64.
    let f32_d64 = CellScenario::new(CellFamily::ATTENTION, Phase::Decode, NumericProfile::BF16)
        .with_kv(KvCacheEncoding::F32)
        .with_attention(shape(8, 2, 64, 4));
    assert_eq!(
        ATTENTION_DECODE_LANES_STACKED.scenario_rejections(&f32_d64),
        [
            Rejection::KvEncoding(KvCacheEncoding::F32),
            Rejection::HeadDim(64)
        ]
    );

    // Pooled verify accepts multi-slot verify batches over FP8/NVFP4 KV and quotes 4x grouped partials.
    let pooled = CellScenario::new(CellFamily::ATTENTION, Phase::Verify, NumericProfile::BF16)
        .with_kv(KvCacheEncoding::Fp8E4m3)
        .with_attention(shape(8, 2, 128, VERIFY_LANES * 4));
    assert_eq!(
        catalog.resolve(&pooled, &sm80)?.cell.id(),
        ATTENTION_VERIFY_POOLED.id()
    );
    let verify_shape = ScratchShape {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 128,
        lanes: VERIFY_LANES * 4,
    };
    assert_eq!(
        ATTENTION_VERIFY_POOLED
            .scratch()
            .quote(verify_shape)?
            .fixed_bytes,
        4 * ATTENTION_VERIFY_GROUPED
            .scratch()
            .quote(verify_shape)?
            .fixed_bytes
    );
    Ok(())
}

/// Projection row-rung geometry distinguishes narrow/skinny/GEMV/unaligned/grouped-int/legacy-split cells.
#[test]
fn projection_row_rungs_and_specialized_cells_resolve_and_reject_accurately() -> Result<()> {
    let catalog = catalog()?;
    let sm120 = CellTarget::cuda_architecture(Arch::Sm120.capability());

    // Unaligned single-row BF16 decode rejects GEMV by column multiple and falls through to cuBLAS/MMA.
    let unaligned_bf16 =
        CellScenario::new(CellFamily::PROJECTION, Phase::Decode, NumericProfile::BF16)
            .with_projection(ProjectionGeometry {
                rows: 1,
                outputs: 64,
                columns: 12,
            });
    assert_eq!(
        PROJECTION_BF16_GEMV.scenario_rejections(&unaligned_bf16),
        [Rejection::Columns(12)]
    );
    assert_eq!(
        catalog.resolve(&unaligned_bf16, &sm120)?.cell.id(),
        PROJECTION_BF16_CUBLAS.id()
    );

    // Narrow and skinny BF16 prompt cells enforce row-rung, output-width, and column-alignment bounds.
    let narrow_ok = CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16)
        .with_projection(ProjectionGeometry {
            rows: 64,
            outputs: 32,
            columns: 256,
        });
    assert_eq!(PROJECTION_BF16_NARROW.scenario_rejections(&narrow_ok), []);
    assert_eq!(
        PROJECTION_BF16_SKINNY.scenario_rejections(&narrow_ok),
        [Rejection::Outputs(32)]
    );
    let skinny_ok = CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16)
        .with_projection(ProjectionGeometry {
            rows: 64,
            outputs: 8,
            columns: 256,
        });
    assert_eq!(PROJECTION_BF16_SKINNY.scenario_rejections(&skinny_ok), []);
    let too_few_rows =
        CellScenario::new(CellFamily::PROJECTION, Phase::Prefill, NumericProfile::BF16)
            .with_projection(ProjectionGeometry {
                rows: 4,
                outputs: 8,
                columns: 256,
            });
    assert_eq!(
        PROJECTION_BF16_NARROW.scenario_rejections(&too_few_rows),
        [Rejection::Lanes(4)]
    );
    assert_eq!(
        PROJECTION_BF16_SKINNY.scenario_rejections(&too_few_rows),
        [Rejection::Lanes(4)]
    );
    assert_eq!(PROJECTION_BF16_MMA.scenario_rejections(&too_few_rows), []);

    // Unaligned FP8 channel decode rejects GEMV and resolves to cublasLt on sm_120.
    let unaligned_fp8 = CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Decode,
        NumericProfile::FP8_CHANNEL,
    )
    .with_projection(ProjectionGeometry {
        rows: 1,
        outputs: 256,
        columns: 12,
    });
    assert_eq!(
        catalog.resolve(&unaligned_fp8, &sm120)?.cell.id(),
        PROJECTION_FP8_CHANNEL_CUBLASLT.id()
    );
    Ok(())
}

/// Specialized FP8 block cublasLt, legacy NVFP4 split-K, and grouped-int cells resolve and quote.
#[test]
fn specialized_fp8_nvfp4_and_grouped_int_cells_resolve_and_quote() -> Result<()> {
    let catalog = catalog()?;
    let sm120 = CellTarget::cuda_architecture(Arch::Sm120.capability());

    // Block-128 FP8 cublasLt requires 128-aligned columns and cublasLt library.
    let fp8_blk = CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Prefill,
        NumericProfile::FP8_BLOCK_128,
    )
    .with_projection(ProjectionGeometry {
        rows: 64,
        outputs: 256,
        columns: 256,
    });
    assert_eq!(
        PROJECTION_FP8_BLOCK_CUBLASLT.scenario_rejections(&fp8_blk),
        []
    );

    // Legacy NVFP4 split-K accepts width 32 and quotes 4 * 32 * outputs * 4 bytes.
    let split_shape = ProjectionGeometry {
        rows: 32,
        outputs: 256,
        columns: 1024,
    };
    let legacy_fp4 = CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Prefill,
        NumericProfile::NVFP4,
    )
    .with_projection(split_shape);
    assert_eq!(
        PROJECTION_NVFP4_LEGACY_SPLIT.scenario_rejections(&legacy_fp4),
        []
    );
    assert_eq!(
        PROJECTION_NVFP4_LEGACY_SPLIT
            .scratch()
            .quote_projection(split_shape)?,
        4 * 32 * 256 * 4
    );

    // Grouped-int resolves to GEMV for single-row decode and rows for prefill.
    let gi_decode = CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Decode,
        NumericProfile::GROUPED_INT,
    )
    .with_projection(ProjectionGeometry {
        rows: 1,
        outputs: 256,
        columns: 256,
    });
    assert_eq!(
        catalog.resolve(&gi_decode, &sm120)?.cell.id(),
        PROJECTION_GROUPED_INT_GEMV.id()
    );
    let gi_prefill = CellScenario::new(
        CellFamily::PROJECTION,
        Phase::Prefill,
        NumericProfile::GROUPED_INT,
    )
    .with_projection(ProjectionGeometry {
        rows: 64,
        outputs: 256,
        columns: 256,
    });
    assert_eq!(
        catalog.resolve(&gi_prefill, &sm120)?.cell.id(),
        PROJECTION_GROUPED_INT_ROWS.id()
    );
    Ok(())
}

/// Sparse selection and QSA attention cells declare exact per-row, header, and partial formulas.
#[test]
fn sparse_attention_and_pooled_verify_cells_quote_exact_scratch() -> Result<()> {
    let shape = SparseScratchShape {
        rows: 2,
        query_heads: 1,
        head_dim: QSA_HEAD_DIM,
        top_blocks: 2,
        topk_tokens: 96,
        partial_rows: 10,
    };
    let mut plan = ScratchPlan::default();
    plan.add_sparse(&SPARSE_ATTENTION_PAGED, shape)?;
    plan.add_sparse(&SPARSE_ATTENTION_FLASHINFER_QSA, shape)?;
    // Selection: 2 * (2 + 1) * 4 = 24, and 10 partial lists of 2 blocks (80).
    // QSA: queries 2*256*2 (1024) + indices 2*(96+2)*4 (784) + header 32 + partials 10*257*4 (10280).
    assert_eq!(
        plan.quote()?.fixed_bytes,
        24 + 80 + 1024 + 784 + 32 + 10_280
    );
    assert_eq!(
        ATTENTION_VERIFY_POOLED
            .scratch()
            .quote_partial_planes(128, 256)?,
        Some((128 * 256 * 4, 128 * 4, 2))
    );
    Ok(())
}
