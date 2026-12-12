use super::super::safetensors::{BF16_VALIDATE_BLOCK_BYTES, TensorDtype, validate_float_bytes};

#[test]
fn validate_float_bytes_accepts_finite_bf16_across_multiple_blocks() {
    let count = (BF16_VALIDATE_BLOCK_BYTES / 2) * 3 + 5;
    let mut bytes = Vec::with_capacity(count * 2);
    for idx in 0..count {
        let value = u16::try_from((idx * 13) & 0x7fff).unwrap_or(0) & !0x7f80;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    assert!(validate_float_bytes(&bytes, TensorDtype::BF16).is_ok());
}

#[test]
fn validate_float_bytes_rejects_bf16_nan_and_inf_at_any_offset() {
    let count = (BF16_VALIDATE_BLOCK_BYTES / 2) * 2 + 7;
    let finite = 0x3f80_u16.to_le_bytes();
    for bad in [0x7f80_u16, 0xff80_u16, 0x7fc0_u16] {
        for pos in [0, count / 2, count - 1] {
            let mut bytes = finite.repeat(count);
            bytes[pos * 2..pos * 2 + 2].copy_from_slice(&bad.to_le_bytes());
            assert!(validate_float_bytes(&bytes, TensorDtype::BF16).is_err());
        }
    }
}

#[test]
fn validate_float_bytes_checks_f16_f32_alignment_and_unsupported() {
    let mut f16_bytes = Vec::new();
    f16_bytes.extend_from_slice(&0x3c00_u16.to_le_bytes());
    f16_bytes.extend_from_slice(&0xbc00_u16.to_le_bytes());
    assert!(validate_float_bytes(&f16_bytes, TensorDtype::F16).is_ok());
    f16_bytes.extend_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(validate_float_bytes(&f16_bytes, TensorDtype::F16).is_err());

    let mut f32_bytes = Vec::new();
    f32_bytes.extend_from_slice(&1.5_f32.to_le_bytes());
    assert!(validate_float_bytes(&f32_bytes, TensorDtype::F32).is_ok());
    f32_bytes.extend_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(validate_float_bytes(&f32_bytes, TensorDtype::F32).is_err());

    assert!(validate_float_bytes(&[0u8; 3], TensorDtype::BF16).is_err());
    assert!(validate_float_bytes(&[0u8; 2], TensorDtype::F32).is_err());
    assert!(validate_float_bytes(&[0u8; 4], TensorDtype::U8).is_err());
}
