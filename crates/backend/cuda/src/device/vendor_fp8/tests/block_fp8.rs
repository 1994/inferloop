use super::super::block_fp8::{
    BlockAccumModes, ProbeOutcome, VerifiedBlockModes, check_probe_numerics,
};

#[test]
fn verified_block_modes_select_f32_bf16_and_fast_accum_independently() {
    let f32_only = VerifiedBlockModes {
        f32: BlockAccumModes {
            standard: true,
            fast_accum: false,
        },
        bf16: BlockAccumModes::default(),
    };
    assert!(f32_only.supports_any());
    assert!(f32_only.supports_f32());
    assert!(!f32_only.supports_bf16());
    assert_eq!(f32_only.fast_accum_modes(false), [Some(false), None]);
    assert_eq!(f32_only.fast_accum_modes(true), [None, None]);

    let bf16_fast_only = VerifiedBlockModes {
        f32: BlockAccumModes::default(),
        bf16: BlockAccumModes {
            standard: false,
            fast_accum: true,
        },
    };
    assert!(bf16_fast_only.supports_any());
    assert!(!bf16_fast_only.supports_f32());
    assert!(bf16_fast_only.supports_bf16());
    assert_eq!(bf16_fast_only.fast_accum_modes(true), [None, Some(true)]);
}

#[test]
fn probe_numerics_classifies_supported_non_finite_low_signal_and_tolerance() {
    let tol = 1.0 / 128.0;
    assert_eq!(
        check_probe_numerics(&[10.0, -20.05], &[10.0, -20.0], tol),
        ProbeOutcome::Supported
    );
    assert_eq!(
        check_probe_numerics(&[f32::NAN, 1.0], &[1.0, 1.0], tol),
        ProbeOutcome::NonFinite
    );
    assert!(matches!(
        check_probe_numerics(&[0.01, -0.02], &[0.01, -0.02], tol),
        ProbeOutcome::SignalTooLow { .. }
    ));
    assert!(matches!(
        check_probe_numerics(&[10.0, -20.5], &[10.0, -20.0], tol),
        ProbeOutcome::ToleranceExceeded { .. }
    ));
    assert_eq!(ProbeOutcome::Supported.summary(), "ok");
    assert_eq!(ProbeOutcome::NoCandidates.summary(), "no_candidates");
    assert!(
        ProbeOutcome::DescriptorError("status 7".to_owned())
            .summary()
            .contains("descriptor_error(status 7)")
    );
}
