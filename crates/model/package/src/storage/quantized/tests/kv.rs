use super::super::*;
#[test]
fn checkpoint_kv_storage_is_declared_independently_of_weights() -> Result<()> {
    assert_eq!(declared_kv_dtype(&serde_json::Value::Null)?, None);
    let mut scheme = serde_json::json!({"num_bits":8,"type":"float","strategy":"tensor","dynamic":false,"symmetric":true});
    assert_eq!(declared_kv_dtype(&scheme)?, Some(TensorDtype::F8E4m3));
    scheme["dynamic"] = true.into();
    assert!(declared_kv_dtype(&scheme).is_err());
    scheme["dynamic"] = false.into();
    scheme["type"] = "int".into();
    assert!(declared_kv_dtype(&scheme).is_err());
    Ok(())
}

fn packed_source(dtype: TensorDtype, shape: Vec<usize>) -> WeightSource {
    WeightSource {
        name: "w".into(),
        shard: "s".into(),
        dtype,
        shape,
        bytes: 0,
        view: None,
    }
}

#[test]
fn fp8_block_binding_rejects_non_dividing_blocks_and_scale_shapes() {
    let data = packed_source(TensorDtype::F8E4m3, vec![4, 8]);
    let scale = packed_source(TensorDtype::F32, vec![2, 4]);
    assert!(validate_fp8_block("w", &[4, 8], [2, 2], &data, &scale).is_ok());
    // A block that does not divide the shape fails for divisibility, not for the payload.
    assert_eq!(
        validate_fp8_block("w", &[4, 8], [3, 2], &data, &scale)
            .unwrap_err()
            .code,
        ErrorCode::InvalidInput
    );
    assert!(validate_fp8_block("w", &[4, 8], [0, 2], &data, &scale).is_err());
    let wrong_scale = packed_source(TensorDtype::F32, vec![2, 3]);
    assert!(validate_fp8_block("w", &[4, 8], [2, 2], &data, &wrong_scale).is_err());
    let integer_scale = packed_source(TensorDtype::U8, vec![2, 4]);
    assert!(validate_fp8_block("w", &[4, 8], [2, 2], &data, &integer_scale).is_err());
}

#[test]
fn nvfp4_binding_rejects_packed_and_group_mismatches() {
    let data = packed_source(TensorDtype::U8, vec![4, 16]);
    let scale = packed_source(TensorDtype::F8E4m3, vec![4, 2]);
    assert!(validate_nvfp4("w", &[4, 32], &data, &scale).is_ok());
    assert!(
        validate_nvfp4(
            "w",
            &[4, 32],
            &data,
            &packed_source(TensorDtype::F8E4m3, vec![4, 3])
        )
        .is_err()
    );
    // A width that is not a whole number of groups fails for grouping; the payload matches.
    assert!(
        validate_nvfp4(
            "w",
            &[4, 30],
            &packed_source(TensorDtype::U8, vec![4, 15]),
            &packed_source(TensorDtype::F8E4m3, vec![4, 1])
        )
        .is_err()
    );
    assert!(
        validate_nvfp4(
            "w",
            &[4, 32],
            &packed_source(TensorDtype::U8, vec![4, 17]),
            &scale
        )
        .is_err()
    );
    let weight = DeviceWeight::Nvfp4 {
        data,
        scale,
        global: packed_source(TensorDtype::F32, vec![1]),
        input_global: packed_source(TensorDtype::F32, vec![1]),
    };
    assert_eq!(weight.shape(), [4, 32]);
    assert_eq!(weight.encoding(), WeightEncoding::Nvfp4);
    assert_eq!(weight.data().shape, [4, 16]);
}

#[test]
fn each_encoding_carries_its_own_token_input_flag() {
    let source = || packed_source(TensorDtype::F8E4m3, vec![4, 8]);
    let channel = DeviceWeight::Fp8Channel {
        data: source(),
        scale: packed_source(TensorDtype::F32, vec![4, 1]),
        token_input: true,
    };
    assert!(channel.token_input());
    let block = DeviceWeight::Fp8Block {
        data: source(),
        scale: packed_source(TensorDtype::F32, vec![2, 4]),
        block: [2, 2],
        token_input: false,
    };
    assert!(!block.token_input());
    assert!(!DeviceWeight::Float { data: source() }.token_input());
}

#[test]
fn default_kv_cache_resolves_declaration_then_checkpoint_dtype() -> Result<()> {
    assert_eq!(
        checkpoint_dtype(&serde_json::json!({"dtype": "float16"})),
        Some(TensorDtype::F16)
    );
    assert_eq!(
        checkpoint_dtype(&serde_json::json!({"torch_dtype": "bfloat16"})),
        Some(TensorDtype::BF16)
    );
    assert_eq!(
        checkpoint_dtype(&serde_json::json!({"dtype": "float32"})),
        Some(TensorDtype::F32)
    );
    assert_eq!(checkpoint_dtype(&serde_json::json!({})), None);
    assert_eq!(
        checkpoint_dtype(&serde_json::json!({"text_config": {"torch_dtype": "float16"}})),
        Some(TensorDtype::F16)
    );
    assert_eq!(
        checkpoint_dtype(&serde_json::json!({"text_config": {"dtype": "bfloat16"}})),
        Some(TensorDtype::BF16)
    );

    Ok(())
}
