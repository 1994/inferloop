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

#[test]
fn packed_expert_views_are_bounded_and_match_individual_weights() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let mut ordinary = QuantizedPackage::open(root.join("qwen-moe-tiny"), ModelId::ONE)?;
    let mut packed = QuantizedPackage::open(root.join("qwen-moe-packed-tiny"), ModelId::ONE)?;
    for slot in [
        "layers.0.mlp.experts.1.gate_proj.weight",
        "layers.1.mlp.experts.3.up_proj.weight",
        "layers.0.mlp.experts.2.down_proj.weight",
    ] {
        let first = ordinary.weights[slot].data().clone();
        let second = packed.weights[slot].data().clone();
        assert_eq!(ordinary.read(&first, 1024)?, packed.read(&second, 1024)?);
        assert!(packed.read(&second, second.bytes - 1).is_err());
        let mut invalid = second;
        invalid.view.as_mut().unwrap().element_offset = u64::MAX;
        assert!(packed.read(&invalid, 1024).is_err());
    }
    Ok(())
}

#[test]
fn fused_linear_projection_rejects_out_of_range_gather_rows() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-next-moe-tiny");
    let mut package = QuantizedPackage::open(root, ModelId::ONE)?;
    let mut source = package.weights["layers.0.linear_attn.in_proj_z.weight"]
        .data()
        .clone();
    assert_eq!(package.read(&source, 1024)?.len() as u64, source.bytes);
    assert!(package.read_view(&source, 1024).is_err());
    source.view.as_mut().unwrap().rows[0] = usize::MAX;
    assert!(package.read(&source, 1024).is_err());
    Ok(())
}

#[test]
fn column_views_gather_each_row_slice() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-moe-tiny");
    let mut package = QuantizedPackage::open(root, ModelId::ONE)?;
    let source = package
        .weights
        .values()
        .find(|weight| {
            let shape = weight.shape();
            weight.encoding() == WeightEncoding::Float
                && weight.data().view.is_none()
                && shape.len() == 2
                && shape[1] >= 4
        })
        .map(|weight| weight.data().clone())
        .expect("a dense matrix weight");
    let [rows, columns] = source.shape[..] else {
        unreachable!()
    };
    let element = usize::try_from(source.dtype.bytes()).unwrap();
    let whole = package.read(&source, u64::MAX)?;
    let (first, count) = (1, columns / 2);
    let mut slice = source.clone();
    slice.shape = vec![rows, count];
    slice.bytes = (rows * count * element) as u64;
    slice.view = Some(WeightView {
        stored_shape: source.shape.clone(),
        element_offset: 0,
        rows: Vec::new(),
        columns: Some([first, count]),
    });
    let expected: Vec<u8> = whole
        .chunks(columns * element)
        .flat_map(|row| row[first * element..(first + count) * element].to_vec())
        .collect();
    assert_eq!(package.read(&slice, u64::MAX)?, expected);
    assert!(package.read_view(&slice, u64::MAX).is_err());
    let mut outside = slice;
    outside.view.as_mut().unwrap().columns = Some([columns - count + 1, count]);
    assert!(package.read(&outside, u64::MAX).is_err());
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

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-moe-tiny");
    let mut package = QuantizedPackage::open(root, ModelId::ONE)?;
    let cases = [
        (
            Some(TensorDtype::F8E4m3),
            Some(TensorDtype::F16),
            Some(KvCacheEncoding::Fp8E4m3),
            KvCacheEncoding::Fp8E4m3,
        ),
        (
            Some(TensorDtype::F16),
            None,
            Some(KvCacheEncoding::F16),
            KvCacheEncoding::F16,
        ),
        (None, Some(TensorDtype::F16), None, KvCacheEncoding::F16),
        (None, Some(TensorDtype::BF16), None, KvCacheEncoding::Bf16),
        (None, Some(TensorDtype::F32), None, KvCacheEncoding::Bf16),
        (None, None, None, KvCacheEncoding::Bf16),
    ];
    for (declared, model_dtype, expected_declared, expected_default) in cases {
        package.kv_cache_dtype = declared;
        package.checkpoint_dtype = model_dtype;
        assert_eq!(package.declared_kv_cache()?, expected_declared);
        assert_eq!(package.default_kv_cache()?, expected_default);
    }
    Ok(())
}
