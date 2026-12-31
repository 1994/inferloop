//! Host-side checks for the single ordered fused-run table and `record_program` quantization
//! priority.
use super::{CaptureMode, FUSED_RUN_ORDER, FusedRunKind, quant_blocks_fused_run};
use crate::resident::nvfp4_gemm::QuantKind;

fn eligible_kinds(mode: CaptureMode) -> Vec<FusedRunKind> {
    FUSED_RUN_ORDER
        .iter()
        .copied()
        .filter(|entry| entry.supports(mode))
        .map(|entry| entry.kind)
        .collect()
}

#[test]
fn fused_run_order_preserves_mode_sets_and_priorities() {
    // Single-lane flat decode runs every fused family in exact priority order.
    assert_eq!(
        eligible_kinds(CaptureMode::Flat),
        vec![
            FusedRunKind::ResidualProjection,
            FusedRunKind::StreamGateProjection,
            FusedRunKind::DenseGroup,
            FusedRunKind::NormedMix,
            FusedRunKind::NormedGroup,
            FusedRunKind::MoeFusedRun,
            FusedRunKind::StreamResidualFusedRun,
            FusedRunKind::ResidualNorm,
            FusedRunKind::NormRopeFlat,
            FusedRunKind::ProductRun,
            FusedRunKind::AttentionInputBatch,
        ]
    );

    // Pooled slot decode keeps multi-row dense groups, depth mix + norm, and row-independent runs.
    assert_eq!(
        eligible_kinds(CaptureMode::Pooled),
        vec![
            FusedRunKind::StreamGateProjection,
            FusedRunKind::DenseGroup,
            FusedRunKind::NormedMix,
            FusedRunKind::MoeFusedRun,
            FusedRunKind::StreamResidualFusedRun,
            FusedRunKind::ResidualNorm,
            FusedRunKind::ProductRun,
        ]
    );

    // Pooled verification with features omits depth mix + norm and flat-only runs.
    assert_eq!(
        eligible_kinds(CaptureMode::Verification { slots: 4 }),
        vec![
            FusedRunKind::StreamGateProjection,
            FusedRunKind::DenseGroup,
            FusedRunKind::MoeFusedRun,
            FusedRunKind::StreamResidualFusedRun,
            FusedRunKind::ResidualNorm,
            FusedRunKind::ProductRun,
        ]
    );

    // Batched prompt and non-feature verification runs keep only the row-independent set.
    assert_eq!(
        eligible_kinds(CaptureMode::Batched),
        vec![
            FusedRunKind::MoeFusedRun,
            FusedRunKind::StreamResidualFusedRun,
            FusedRunKind::ProductRun,
        ]
    );

    // Prefill, rotary prefill, and per-lane row modes never invoke whole-batch fused runs.
    for mode in [
        CaptureMode::Prefill,
        CaptureMode::PrefillRotary,
        CaptureMode::Row(0),
    ] {
        assert_eq!(eligible_kinds(mode), Vec::new());
    }
}

#[test]
fn quant_priority_preserves_fp4_single_row_and_all_quant_multi_row_deferral() {
    let fp4 = Some(QuantKind::Fp4(1.0_f32.to_bits()));
    let fp8_token = Some(QuantKind::Fp8Token);
    let fp8_block = Some(QuantKind::Fp8Block);

    // Single-row flat decode defers only to FP4 quantized CSE pairs so FP8/BF16 dense groups fire.
    assert!(quant_blocks_fused_run(CaptureMode::Flat, 1, fp4));
    assert!(!quant_blocks_fused_run(CaptureMode::Flat, 1, fp8_token));
    assert!(!quant_blocks_fused_run(CaptureMode::Flat, 1, fp8_block));
    assert!(!quant_blocks_fused_run(CaptureMode::Flat, 1, None));

    // Multi-row widths defer to every quantized CSE pair.
    assert!(quant_blocks_fused_run(CaptureMode::Flat, 2, fp4));
    assert!(quant_blocks_fused_run(CaptureMode::Flat, 2, fp8_token));
    assert!(quant_blocks_fused_run(CaptureMode::Flat, 2, fp8_block));
    assert!(!quant_blocks_fused_run(CaptureMode::Flat, 2, None));
}
