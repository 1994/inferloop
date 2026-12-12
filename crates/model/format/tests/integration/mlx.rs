//! MLX affine decoding against values produced by MLX itself (`mx.quantize` / `mx.dequantize`).
use infer_format::dequantize_affine;
use infer_ir::AffineFormat;
use serde_json::Value;
use std::error::Error;

const FIXTURE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/mlx_affine.json"
));

#[expect(
    clippy::cast_possible_truncation,
    reason = "the fixture stores MLX float32 values; JSON widened them to f64 losslessly"
)]
fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect()
        })
        .unwrap_or_default()
}

fn words(value: &Value) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    for word in value.as_array().ok_or("codes")? {
        bytes.extend_from_slice(&u32::try_from(word.as_u64().ok_or("code word")?)?.to_le_bytes());
    }
    Ok(bytes)
}

#[test]
fn affine_decoding_matches_mlx_dequantize() -> Result<(), Box<dyn Error>> {
    let fixture: Value = serde_json::from_str(FIXTURE)?;
    let cases = fixture["cases"].as_array().ok_or("cases")?;
    assert_eq!(
        cases.len(),
        4,
        "fixture covers 4/8-bit codes at two group sizes each"
    );
    for case in cases {
        let bits = u32::try_from(case["bits"].as_u64().ok_or("bits")?)?;
        let group = u32::try_from(case["group"].as_u64().ok_or("group")?)?;
        let columns = usize::try_from(case["columns"].as_u64().ok_or("columns")?)?;
        let format = AffineFormat::new(bits, group)?;
        let expected = floats(&case["values"]);
        let mut actual = vec![0.0; expected.len()];
        dequantize_affine(
            format,
            &words(&case["codes"])?,
            &floats(&case["scales"]),
            &floats(&case["biases"]),
            columns,
            &mut actual,
        )?;
        for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
            // MLX rounds `scale * q + bias` fused or in two steps depending on its kernel; one
            // ulp covers either.
            assert!(
                (got - want).abs() <= f32::EPSILON * want.abs().max(1.0),
                "{bits}-bit group {group} value {index}: {got} vs {want}"
            );
        }
    }
    assert!(AffineFormat::new(3, 64).is_err());
    Ok(())
}
