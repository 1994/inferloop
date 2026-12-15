//! MLX checkpoints whose routed experts `mlx_lm` stacks into `switch_mlp` banks.
use infer_core::{Error, ModelId, Result};
use infer_model_providers::default_registry;
use infer_models::{DeviceWeight, QuantizedPackage, ValueTransform, WeightEncoding};
use std::collections::BTreeMap;
use std::env::temp_dir;
use std::fs::{create_dir_all, remove_dir_all, write};
use std::iter::repeat_n;
use std::path::{Path, PathBuf};
use std::process::id as process_id;

const HIDDEN: usize = 64;
const EXPERT_ROWS: usize = 32;
const EXPERTS: usize = 2;
const VOCAB: usize = 32;
const HEAD_DIM: usize = 32;
/// 4-bit codes, eight per 32-bit word.
const CODES_PER_WORD: usize = 8;
const GROUP: usize = 32;

struct Tensors(BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>);

impl Tensors {
    fn float(&mut self, name: &str, shape: &[usize]) {
        let bytes = vec![0; shape.iter().product::<usize>() * size_of::<f32>()];
        self.0.insert(name.into(), ("F32", shape.to_vec(), bytes));
    }

    /// A stacked bank whose every element of expert `e` is the byte `e + 1 + tag`, so a view
    /// that lands on the wrong expert reads different bytes.
    fn bank(&mut self, name: &str, dtype: &'static str, shape: &[usize], width: usize, tag: u8) {
        let per_expert = shape[1..].iter().product::<usize>() * width;
        let mut bytes = Vec::with_capacity(per_expert * EXPERTS);
        for expert in 0..EXPERTS {
            let value = u8::try_from(expert).unwrap_or(u8::MAX) + 1 + tag;
            bytes.extend(repeat_n(value, per_expert));
        }
        self.0.insert(name.into(), (dtype, shape.to_vec(), bytes));
    }

    fn write(self, path: &Path) -> Result<()> {
        let mut header = BTreeMap::new();
        let mut payload = Vec::new();
        for (name, (dtype, shape, bytes)) in self.0 {
            let start = payload.len();
            payload.extend(bytes);
            header.insert(
                name,
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
            );
        }
        let mut encoded = serde_json::to_vec(&header).map_err(|e| Error::invalid(e.to_string()))?;
        while !encoded.len().is_multiple_of(8) {
            encoded.push(b' ');
        }
        let mut file = (encoded.len() as u64).to_le_bytes().to_vec();
        file.extend(encoded);
        file.extend(payload);
        write(path, file).map_err(|e| Error::invalid(e.to_string()))
    }
}

/// A one-layer `qwen3_moe` MLX package with 4-bit affine expert banks.
fn package() -> Result<PathBuf> {
    let root = temp_dir().join(format!("infer-mlx-moe-{}", process_id()));
    create_dir_all(&root).map_err(|e| Error::invalid(e.to_string()))?;
    let config = serde_json::json!({
        "model_type": "qwen3_moe", "hidden_size": HIDDEN, "intermediate_size": 2 * HIDDEN,
        "moe_intermediate_size": EXPERT_ROWS, "num_experts": EXPERTS, "num_experts_per_tok": 1,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": HEAD_DIM, "vocab_size": VOCAB, "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "norm_topk_prob": true,
        "decoder_sparse_step": 1, "mlp_only_layers": [], "tie_word_embeddings": false,
        "quantization": {"group_size": GROUP, "bits": 4}
    });
    write(
        root.join("config.json"),
        serde_json::to_vec(&config).map_err(|e| Error::invalid(e.to_string()))?,
    )
    .map_err(|e| Error::invalid(e.to_string()))?;
    let mut tensors = Tensors(BTreeMap::new());
    tensors.float("model.embed_tokens.weight", &[VOCAB, HIDDEN]);
    tensors.float("model.norm.weight", &[HIDDEN]);
    tensors.float("lm_head.weight", &[VOCAB, HIDDEN]);
    let layer = "model.layers.0";
    for norm in ["input_layernorm", "post_attention_layernorm"] {
        tensors.float(&format!("{layer}.{norm}.weight"), &[HIDDEN]);
    }
    for (projection, rows) in [
        ("q_proj", 2 * HEAD_DIM),
        ("k_proj", HEAD_DIM),
        ("v_proj", HEAD_DIM),
    ] {
        tensors.float(
            &format!("{layer}.self_attn.{projection}.weight"),
            &[rows, HIDDEN],
        );
    }
    tensors.float(
        &format!("{layer}.self_attn.o_proj.weight"),
        &[HIDDEN, 2 * HEAD_DIM],
    );
    for norm in ["q_norm", "k_norm"] {
        tensors.float(&format!("{layer}.self_attn.{norm}.weight"), &[HEAD_DIM]);
    }
    tensors.float(&format!("{layer}.mlp.gate.weight"), &[EXPERTS, HIDDEN]);
    for (tag, (projection, rows, columns)) in [
        ("gate_proj", EXPERT_ROWS, HIDDEN),
        ("up_proj", EXPERT_ROWS, HIDDEN),
        ("down_proj", HIDDEN, EXPERT_ROWS),
    ]
    .into_iter()
    .enumerate()
    {
        let bank = format!("{layer}.mlp.switch_mlp.{projection}");
        let tag = u8::try_from(tag * 16).unwrap_or(0);
        let words = [EXPERTS, rows, columns / CODES_PER_WORD];
        tensors.bank(&format!("{bank}.weight"), "U32", &words, 4, tag);
        let groups = [EXPERTS, rows, columns / GROUP];
        tensors.bank(&format!("{bank}.scales"), "F32", &groups, 4, tag + 4);
        tensors.bank(&format!("{bank}.biases"), "F32", &groups, 4, tag + 8);
    }
    tensors.write(&root.join("model.safetensors"))?;
    Ok(root)
}

#[test]
fn each_expert_binds_its_own_slice_of_a_quantized_switch_mlp_bank() -> Result<()> {
    let root = package()?;
    let package = QuantizedPackage::open_with(default_registry()?, &root, ModelId::ONE)?;
    for (tag, projection) in ["gate_proj", "up_proj", "down_proj"]
        .into_iter()
        .enumerate()
    {
        let tag = u8::try_from(tag * 16).unwrap_or(0);
        for expert in 0..EXPERTS {
            // Graph slots name the backbone without the checkpoint prefix.
            let slot = format!("layers.0.mlp.experts.{expert}.{projection}.weight");
            let weight = package
                .weights
                .get(&slot)
                .ok_or_else(|| Error::invalid(format!("unbound {slot}")))?;
            assert!(
                matches!(weight.encoding(), WeightEncoding::MlxAffine(_)),
                "{slot}: {:?}",
                weight.encoding()
            );
            let DeviceWeight::MlxAffine {
                data,
                scales,
                biases,
                ..
            } = weight
            else {
                return Err(Error::invalid("expert is not MLX affine"));
            };
            let expected = u8::try_from(expert).unwrap_or(u8::MAX) + 1 + tag;
            for (source, offset) in [(data, 0), (scales, 4), (biases, 8)] {
                let bytes = package.read_view(source, u64::MAX)?;
                assert_ne!(bytes.len(), 0);
                assert!(
                    bytes.iter().all(|byte| *byte == expected + offset),
                    "{slot}: {} reads another expert",
                    source.name
                );
            }
        }
    }
    remove_dir_all(root).map_err(|e| Error::invalid(e.to_string()))
}

/// `mlx_lm.models.qwen3_5` moves the text backbone under `language_model.model.`, prefixes the
/// remaining text tensors with `language_model.`, and stores its rank-one norms as `1 + w`.
#[test]
fn qwen3_5_names_and_norm_values_follow_the_mlx_lm_layout() -> Result<()> {
    let layout = default_registry()?.mlx().architecture("qwen3_5")?;
    assert_eq!(
        layout.stored_name("model.language_model.layers.0.self_attn.q_proj.weight"),
        "language_model.model.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        layout.stored_name("lm_head.weight"),
        "language_model.lm_head.weight"
    );
    for norm in [
        "language_model.model.layers.3.input_layernorm.weight",
        "language_model.model.layers.3.self_attn.q_norm.weight",
        "language_model.model.norm.weight",
    ] {
        assert_eq!(layout.transform(norm, 1), ValueTransform::PlusOne, "{norm}");
    }
    let projection = "language_model.model.layers.3.mlp.down_proj.weight";
    assert_eq!(layout.transform(projection, 2), ValueTransform::Identity);
    assert_eq!(
        layout.expert_bank("model.layers.0.mlp.experts.1.up_proj.weight"),
        None
    );
    Ok(())
}
