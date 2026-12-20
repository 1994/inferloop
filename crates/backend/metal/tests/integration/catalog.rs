use infer_backend_metal::MetalKernels;
use infer_backend_metal::catalog::{
    ATTENTION_GQA_VECTOR, ATTENTION_GQA_WIDE, ATTENTION_PER_ROW, ATTENTION_PREFILL_BLOCKED,
    ENCODER_ATTENTION_BIDIR, PROJECTION_BLOCKS_MATRIX, PROJECTION_BLOCKS_VECTOR,
    PROJECTION_DENSE_MATRIX, PROJECTION_DENSE_VECTOR, catalog, compatibility_entries,
    kernel_selections,
};
use infer_core::Result;
use infer_ir::kernel_catalog::{
    AttentionConstraints, AttentionGeometry, CellFamily, CellScenario, CellTarget, NumericProfile,
    Phase, Phases, Rejection, SelectionGroup,
};
use infer_ir::{KernelTierStatus, KvCacheEncoding};
use infer_spi::KernelProvider;

const fn attention_scenario(phase: Phase, head_dim: usize, kv: KvCacheEncoding) -> CellScenario {
    CellScenario {
        family: CellFamily::ATTENTION,
        phase,
        profile: NumericProfile::F32,
        kv: Some(kv),
        attention: Some(AttentionGeometry {
            query_heads: 8,
            kv_heads: 2,
            head_dim,
            lanes: None,
            page_tokens: Some(16),
            window: None,
        }),
    }
}

#[test]
fn metal_catalog_validates_and_matches_provider() -> Result<()> {
    let declared = catalog()?;
    let provided = MetalKernels
        .catalog()?
        .ok_or_else(|| infer_core::Error::invariant("MetalKernels must expose a catalog"))?;
    assert_eq!(declared.cells().len(), provided.cells().len());
    assert_ne!(declared.cells().len(), 0);
    Ok(())
}

#[test]
fn metal_selections_and_compatibility_reflect_device_features() -> Result<()> {
    let apple = CellTarget::metal(32, true);
    let selections = kernel_selections(&apple)?;
    assert_ne!(selections, Vec::new());
    assert!(selections.iter().all(|s| s.cell.is_some()));
    assert!(
        selections
            .iter()
            .all(|s| s.framework.as_deref() == Some("msl"))
    );

    let compat = compatibility_entries(&apple);
    assert!(compat.iter().all(|e| e.status == KernelTierStatus::Active));

    let no_matrix = CellTarget::metal(32, false);
    let compat_no_matrix = compatibility_entries(&no_matrix);
    let by_family = |name: &str| {
        compat_no_matrix
            .iter()
            .find(|e| e.family == name)
            .map(|e| e.status)
    };
    assert_eq!(by_family("dense_gemm"), Some(KernelTierStatus::Fallback));
    assert_eq!(
        by_family("block_quant_gemm"),
        Some(KernelTierStatus::Fallback)
    );
    assert_eq!(
        by_family("attention_prefill"),
        Some(KernelTierStatus::Fallback)
    );
    assert_eq!(
        by_family("attention_decode"),
        Some(KernelTierStatus::Active)
    );
    assert_eq!(
        by_family("encoder_attention"),
        Some(KernelTierStatus::Active)
    );

    let narrow = CellTarget::metal(16, false);
    let compat_narrow = compatibility_entries(&narrow);
    assert!(
        compat_narrow
            .iter()
            .all(|e| e.status == KernelTierStatus::Unsupported)
    );
    Ok(())
}

#[test]
fn metal_catalog_resolves_attention_scenarios() -> Result<()> {
    let catalog = catalog()?;
    let apple = CellTarget::metal(32, true);

    assert_eq!(
        catalog
            .resolve(
                &attention_scenario(Phase::Prefill, 128, KvCacheEncoding::F16),
                &apple
            )?
            .cell
            .id(),
        ATTENTION_PREFILL_BLOCKED.id()
    );
    assert_eq!(
        catalog
            .resolve(
                &attention_scenario(Phase::Prefill, 96, KvCacheEncoding::F32),
                &apple
            )?
            .cell
            .id(),
        ATTENTION_GQA_VECTOR.id()
    );
    assert_eq!(
        catalog
            .resolve(
                &attention_scenario(Phase::Decode, 128, KvCacheEncoding::F16),
                &apple
            )?
            .cell
            .id(),
        ATTENTION_GQA_VECTOR.id()
    );
    assert_eq!(
        catalog
            .resolve(
                &attention_scenario(Phase::Decode, 256, KvCacheEncoding::F32),
                &apple
            )?
            .cell
            .id(),
        ATTENTION_GQA_WIDE.id()
    );
    assert!(
        catalog
            .resolve(
                &attention_scenario(Phase::Decode, 128, KvCacheEncoding::Fp8E4m3),
                &apple
            )
            .is_err()
    );
    assert!(
        catalog
            .resolve(
                &attention_scenario(Phase::Decode, 512, KvCacheEncoding::F32),
                &apple
            )
            .is_err()
    );
    assert_eq!(ATTENTION_PER_ROW.id().as_str(), "attention.per_row");
    Ok(())
}

#[test]
fn metal_catalog_resolves_projection_and_encoder_scenarios() -> Result<()> {
    let catalog = catalog()?;
    let apple = CellTarget::metal(32, true);

    let dense_prefill = CellScenario {
        family: CellFamily::PROJECTION,
        phase: Phase::Prefill,
        profile: NumericProfile::BF16,
        kv: None,
        attention: None,
    };
    assert_eq!(
        catalog.resolve(&dense_prefill, &apple)?.cell.id(),
        PROJECTION_DENSE_MATRIX.id()
    );
    let no_matrix = CellTarget::metal(32, false);
    let fallback = catalog.resolve(&dense_prefill, &no_matrix)?;
    assert_eq!(fallback.cell.id(), PROJECTION_DENSE_VECTOR.id());
    assert_eq!(
        fallback.rejected[0].reasons,
        vec![Rejection::SimdgroupMatrix]
    );

    let block_prefill = CellScenario {
        family: CellFamily::PROJECTION,
        phase: Phase::Prefill,
        profile: NumericProfile::GROUPED_INT,
        kv: None,
        attention: None,
    };
    assert_eq!(
        catalog.resolve(&block_prefill, &apple)?.cell.id(),
        PROJECTION_BLOCKS_MATRIX.id()
    );
    let block_decode = CellScenario {
        phase: Phase::Decode,
        profile: NumericProfile::MLX_AFFINE,
        ..block_prefill
    };
    assert_eq!(
        catalog.resolve(&block_decode, &apple)?.cell.id(),
        PROJECTION_BLOCKS_VECTOR.id()
    );

    let bidir = CellScenario {
        family: CellFamily::ENCODER_ATTENTION,
        phase: Phase::Encoder,
        profile: NumericProfile::F32,
        kv: None,
        attention: Some(AttentionGeometry {
            query_heads: 8,
            kv_heads: 8,
            head_dim: 512,
            lanes: None,
            page_tokens: None,
            window: None,
        }),
    };
    assert_eq!(
        catalog.resolve(&bidir, &apple)?.cell.id(),
        ENCODER_ATTENTION_BIDIR.id()
    );
    Ok(())
}

#[test]
fn metal_catalog_proves_supported_groups_and_rejects_oversized_causal_heads() -> Result<()> {
    let catalog = catalog()?;
    let apple = CellTarget::metal(32, true);
    let decoder_phases = Phases::of(&[Phase::Prefill, Phase::Decode]);

    let causal_ok = SelectionGroup::new(
        CellFamily::ATTENTION,
        decoder_phases,
        Some(AttentionConstraints {
            query_heads: 16,
            kv_heads: 4,
            head_dim: 256,
            window: None,
        }),
    );
    catalog.prove(&causal_ok, &apple)?;

    let encoder_ok = SelectionGroup::new(
        CellFamily::ENCODER_ATTENTION,
        Phases::of(&[Phase::Encoder]),
        Some(AttentionConstraints {
            query_heads: 8,
            kv_heads: 8,
            head_dim: 512,
            window: None,
        }),
    );
    catalog.prove(&encoder_ok, &apple)?;

    let causal_too_wide = SelectionGroup::new(
        CellFamily::ATTENTION,
        decoder_phases,
        Some(AttentionConstraints {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 512,
            window: None,
        }),
    );
    assert!(catalog.prove(&causal_too_wide, &apple).is_err());
    Ok(())
}
