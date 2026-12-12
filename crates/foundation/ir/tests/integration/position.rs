//! How token positions reach a model: rotary parameters or a graph-owned relative bias.
use infer_ir::{PositionSpec, Rotary};
use std::error::Error;

#[test]
fn a_rotary_spec_serialized_before_relative_positions_still_reads_as_rotary()
-> Result<(), Box<dyn Error>> {
    let stored = r#"{"rope_theta":5000000.0,"rotary_fraction":1.0,"multimodal_sections":[24,20,20],"interleaved":true}"#;
    let position: PositionSpec = serde_json::from_str(stored)?;
    let rotary = position.rotary().ok_or("a rotary spec")?;
    assert!((rotary.rope_theta - 5_000_000.0).abs() < f64::EPSILON);
    assert_eq!(position.multimodal_sections(), [24, 20, 20]);
    assert_eq!(serde_json::to_string(&position)?, stored);
    Ok(())
}

#[test]
fn a_relative_spec_has_no_rotary_tables_and_round_trips() -> Result<(), Box<dyn Error>> {
    let position = PositionSpec::Relative {
        relative_extent: 1024,
    };
    assert!(position.rotary().is_none());
    assert_eq!(position.multimodal_sections(), &[] as &[usize]);
    let text = serde_json::to_string(&position)?;
    assert_eq!(serde_json::from_str::<PositionSpec>(&text)?, position);
    let rotary = PositionSpec::Rotary(Rotary {
        rope_theta: 10_000.0,
        rotary_fraction: 1.0,
        multimodal_sections: vec![],
        interleaved: false,
    });
    assert_ne!(serde_json::from_str::<PositionSpec>(&text)?, rotary);
    Ok(())
}
