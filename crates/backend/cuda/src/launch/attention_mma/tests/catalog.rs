use crate::launch::attention_mma::Arithmetic;
use crate::launch::attention_mma::catalog::*;
use infer_core::Result;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
    ATTENTION_PREFILL_FA3_GATHERED, ATTENTION_PREFILL_FA3_WIDE, ATTENTION_PREFILL_FLASHINFER_BF16,
    CUTLASS_FMHA_SM90A_ARTIFACT, FLASH_ATTENTION_3_ARTIFACT, FLASHINFER_FA3_ARTIFACT,
    FLASHINFER_PREFILL_ARTIFACT, KV_PAGE_TOKENS,
};
use infer_ir::kernel_catalog::{
    ArtifactSet, AttentionGeometry, CellTarget, CudaTarget, MeasuredEvidence, TargetDevice,
};
use infer_ir::{ComputeCapability, KvCacheEncoding, VendorLibAvailability};
use std::collections::BTreeMap;

#[test]
fn hardware_candidates_cover_sm80_plus_architectures() {
    for supported_arch in [
        "sm_80", "sm_86", "sm_89", "sm_100", "sm_103", "sm_120", "sm_130",
    ] {
        assert_eq!(Variant::candidates(supported_arch), &[Variant::FlashInfer]);
    }
    assert_eq!(
        Variant::candidates("sm_90"),
        &[
            Variant::FlashInferFa3,
            Variant::Fa3Wide,
            Variant::Fa3Gathered,
            Variant::CutlassFmha,
            Variant::FlashInfer,
        ]
    );
    for unsupported in ["sm_70", "sm_75", "sm_", "invalid", ""] {
        assert_eq!(Variant::candidates(unsupported), []);
    }
    assert_eq!(Variant::FlashInfer.name(), "flashinfer");
    assert_eq!(Variant::FlashInferFa3.name(), "flashinfer-fa3");
    assert_eq!(Variant::CutlassFmha.name(), "cutlass-fmha");
    assert!(Variant::CutlassFmha.supports_geometry(64));
    assert!(Variant::CutlassFmha.supports_geometry(128));
    assert!(!Variant::CutlassFmha.supports_geometry(256));
    assert!(Variant::FlashInferFa3.supports_geometry(256));
}

#[test]
fn hopper_settles_on_fa3_without_a_timing_search() {
    assert_eq!(Variant::contenders("sm_90"), &[Variant::FlashInferFa3]);
    assert!(Variant::FlashInferFa3.settled());
    for searched in ["sm_80", "sm_89", "sm_100", "sm_120"] {
        assert_eq!(Variant::contenders(searched), Variant::candidates(searched));
    }
    assert!(!Variant::FlashInfer.settled());
    assert!(!Variant::CutlassFmha.settled());
}

/// Hopper with every prefill artifact this build can carry.
fn hopper() -> CellTarget {
    CellTarget {
        device: TargetDevice::Cuda(CudaTarget {
            capability: ComputeCapability::new(9, 0),
            driver_api: Some(12_800),
            libraries: VendorLibAvailability::all(),
        }),
        artifacts: ArtifactSet::Digested(BTreeMap::from([
            (FLASHINFER_PREFILL_ARTIFACT, "fi-v1".to_owned()),
            (FLASHINFER_FA3_ARTIFACT, "fa3-v1".to_owned()),
            (FLASH_ATTENTION_3_ARTIFACT, "wide-v1".to_owned()),
            (CUTLASS_FMHA_SM90A_ARTIFACT, "cutlass-v1".to_owned()),
        ])),
    }
}

/// The same head counts at 256 and at 128 columns.
fn query_heads() -> [AttentionGeometry; 2] {
    let dim256 = AttentionGeometry {
        query_heads: 24,
        kv_heads: 4,
        head_dim: 256,
        lanes: Some(256),
        page_tokens: Some(KV_PAGE_TOKENS),
        window: None,
    };
    let dim128 = AttentionGeometry {
        head_dim: 128,
        ..dim256
    };
    [dim256, dim128]
}

#[test]
fn only_measured_evidence_puts_a_wide_tile_ahead_of_the_default() {
    let hopper = hopper();
    let [dim256, dim128] = query_heads();
    let bf16 = Some(KvCacheEncoding::Bf16);
    assert_eq!(
        Variant::eligible_on(&hopper, Some(dim256), bf16),
        vec![
            Variant::FlashInferFa3,
            Variant::Fa3Wide,
            Variant::Fa3Gathered,
            Variant::FlashInfer
        ]
    );
    let narrow = Variant::eligible_on(&hopper, Some(dim128), bf16);
    assert!(!narrow.contains(&Variant::Fa3Wide) && !narrow.contains(&Variant::Fa3Gathered));
    assert_eq!(
        Variant::resolve_on(&hopper, Some(dim256), bf16, &[]),
        Some(Variant::FlashInferFa3)
    );
    let gathered = MeasuredEvidence::for_cell(&ATTENTION_PREFILL_FA3_GATHERED, &hopper).unwrap();
    assert_eq!(
        Variant::resolve_on(&hopper, Some(dim256), bf16, &[gathered]),
        Some(Variant::Fa3Gathered)
    );
    let wide = MeasuredEvidence::for_cell(&ATTENTION_PREFILL_FA3_WIDE, &hopper).unwrap();
    assert_eq!(
        Variant::resolve_on(&hopper, Some(dim256), bf16, &[wide]),
        Some(Variant::Fa3Wide)
    );
}

#[test]
fn catalog_eligibility_filters_artifacts_geometry_and_evidence_digests() {
    let hopper = hopper();
    let [dim256, dim128] = query_heads();
    // At dim 256 CUTLASS FMHA is filtered out by catalog geometry; at dim 128 all three qualify.
    assert_eq!(
        Variant::eligible_on(&hopper, Some(dim256), Some(KvCacheEncoding::Fp8E4m3)),
        vec![Variant::FlashInferFa3, Variant::FlashInfer]
    );
    assert_eq!(
        Variant::eligible_on(&hopper, Some(dim128), Some(KvCacheEncoding::Fp8E4m3)),
        vec![
            Variant::FlashInferFa3,
            Variant::CutlassFmha,
            Variant::FlashInfer,
        ]
    );

    // Without evidence Hopper picks FA3; fresh FlashInfer evidence promotes it; stale digest falls back.
    assert_eq!(
        Variant::resolve_on(&hopper, Some(dim256), Some(KvCacheEncoding::Fp8E4m3), &[]),
        Some(Variant::FlashInferFa3)
    );
    let fresh_fi = MeasuredEvidence::for_cell(&ATTENTION_PREFILL_FLASHINFER_BF16, &hopper).unwrap();
    assert_eq!(
        Variant::resolve_on(
            &hopper,
            Some(dim256),
            Some(KvCacheEncoding::Fp8E4m3),
            &[fresh_fi],
        ),
        Some(Variant::FlashInfer)
    );
    let stale_fi = MeasuredEvidence::new(
        ATTENTION_PREFILL_FLASHINFER_BF16.id(),
        Some("fi-stale".to_owned()),
    );
    assert_eq!(
        Variant::resolve_on(
            &hopper,
            Some(dim256),
            Some(KvCacheEncoding::Fp8E4m3),
            &[stale_fi],
        ),
        Some(Variant::FlashInferFa3)
    );
    // Ineligible CUTLASS evidence at dim 256 cannot bypass hard constraints even with a fresh digest.
    let ineligible_cutlass =
        MeasuredEvidence::for_cell(&ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, &hopper).unwrap();
    assert_eq!(
        Variant::resolve_on(
            &hopper,
            Some(dim256),
            Some(KvCacheEncoding::Fp8E4m3),
            &[ineligible_cutlass],
        ),
        Some(Variant::FlashInferFa3)
    );
    // Missing FA3 artifact excludes FA3 and lets FlashInfer win cleanly.
    let mut no_fa3 = hopper;
    no_fa3
        .artifacts
        .retain(|name| name != FLASHINFER_FA3_ARTIFACT);
    assert_eq!(
        Variant::eligible_on(&no_fa3, Some(dim256), Some(KvCacheEncoding::Fp8E4m3)),
        vec![Variant::FlashInfer]
    );
    let stale_fa3 =
        MeasuredEvidence::new(ATTENTION_PREFILL_FA3_BF16.id(), Some("fa3-v1".to_owned()));
    assert_eq!(
        Variant::resolve_on(
            &no_fa3,
            Some(dim256),
            Some(KvCacheEncoding::Fp8E4m3),
            &[stale_fa3],
        ),
        Some(Variant::FlashInfer)
    );
}

#[test]
fn dynamic_width_supports_gqa_and_head_dims_64_128_256() {
    for lanes in [64, 128, 256, 512, 1024, 4096, 65536] {
        assert!(geometry(24, 4, 256, lanes, 0));
        assert!(geometry(16, 2, 256, lanes, 2048));
        assert!(geometry(16, 2, 128, lanes, 2048));
        assert!(geometry(8, 2, 64, lanes, 0));
    }
    for (heads, kv, dim, lanes, window) in [
        (24, 4, 256, 0, 0),
        (24, 4, 256, 63, 0),
        (24, 7, 256, 256, 0),
        (0, 4, 256, 256, 0),
        (24, 0, 256, 256, 0),
        (24, 4, 192, 256, 0),
        (24, 4, 256, 256, usize::MAX),
    ] {
        assert!(!geometry(heads, kv, dim, lanes, window));
    }
    assert!(!geometry(24, 4, 256, usize::MAX, 0));
}

#[test]
fn scratch_charge_scales_with_geometry_and_rejects_overflow() -> Result<()> {
    let fixed = workspace_bytes(0, 256)?;
    let one = workspace_bytes(32768, 256)?;
    let two = workspace_bytes(65536, 256)?;
    assert_eq!(one - fixed, 32768 * 4 * 256 * 2 * 2);
    assert_eq!(two - one, one - fixed);
    assert_eq!(
        workspace_bytes(131_072, 128)?,
        131_072 * 4 * 256 * 4 + 128 * 24 * 256 * 4 + 32
    );
    assert_eq!(
        workspace_bytes_for(Arithmetic::Bf16, 1024, 64, 16 * 128, 2 * 128)?,
        1024 * 2 * 128 * 4 + 64 * 16 * 128 * 4 + 32
    );
    assert!(workspace_bytes(usize::MAX, 256).is_err());
    assert!(workspace_bytes(32768, usize::MAX).is_err());
    Ok(())
}
