//! Public kernel-ABI contracts.
use infer_core::{ErrorCode, Result};
use infer_ir::Sampling;
use infer_kernel_api::abi::{SampleMode, SampleRow, SampleStatus};

fn temperature(value: f32) -> Sampling {
    Sampling {
        temperature: value,
        top_p: 0.9,
        ..Sampling::default()
    }
}

/// The F64 a row's low and high words hold.
fn uniform(low: u32, high: u32) -> f64 {
    f64::from_bits(u64::from(high) << u32::BITS | u64::from(low))
}

#[test]
fn sample_rows_carry_parameters_and_uniforms_bit_exactly() -> Result<()> {
    let draw = SampleRow::draw(&temperature(0.7), 0.375_123)?;
    assert_eq!(draw.mode, SampleMode::Draw.code());
    assert_eq!(draw.top_p.to_bits(), 0.9_f32.to_bits());
    assert_eq!(uniform(draw.uniform_low, draw.uniform_high), 0.375_123);

    let verify = SampleRow::verify(&temperature(1.0), 42, (0.25, 0.999_999_999))?;
    assert_eq!(verify.mode, SampleMode::Verify.code());
    assert_eq!(verify.candidate, 42);
    assert_eq!(uniform(verify.uniform_low, verify.uniform_high), 0.25);
    assert_eq!(
        uniform(verify.correction_low, verify.correction_high),
        0.999_999_999
    );
    assert_eq!(SampleRow::skip().mode, SampleMode::Skip.code());
    Ok(())
}

#[test]
fn a_top_k_past_the_token_abi_keeps_every_token() -> Result<()> {
    let wide = Sampling {
        top_k: Some(usize::MAX),
        ..temperature(1.0)
    };
    assert_eq!(SampleRow::draw(&wide, 0.5)?.top_k, 0);
    let narrow = Sampling {
        top_k: Some(20),
        ..temperature(1.0)
    };
    assert_eq!(SampleRow::draw(&narrow, 0.5)?.top_k, 20);
    Ok(())
}

#[test]
fn sample_rows_reject_penalties_invalid_parameters_and_uniforms_outside_the_unit_interval() {
    let penalized = Sampling {
        presence_penalty: 0.5,
        ..temperature(0.7)
    };
    let refused = SampleRow::draw(&penalized, 0.5).map(|_| ()).unwrap_err();
    assert_eq!(refused.code, ErrorCode::Unsupported);
    let invalid = Sampling {
        top_p: 0.0,
        ..temperature(0.7)
    };
    assert!(SampleRow::draw(&invalid, 0.5).is_err());
    for outside in [1.0, -0.25, f64::NAN, f64::INFINITY] {
        assert!(
            SampleRow::draw(&temperature(0.7), outside).is_err(),
            "{outside}"
        );
        assert!(
            SampleRow::verify(&temperature(0.7), 1, (0.5, outside)).is_err(),
            "{outside}"
        );
    }
}

#[test]
fn every_status_code_round_trips_and_unknown_codes_are_rejected() {
    let statuses = [
        SampleStatus::Drawn,
        SampleStatus::Accepted,
        SampleStatus::Replaced,
        SampleStatus::Fallback,
        SampleStatus::Invalid,
    ];
    for status in statuses {
        assert_eq!(SampleStatus::from_code(status.code()), Some(status));
    }
    assert_eq!(SampleStatus::from_code(u32::MAX), None);
}
