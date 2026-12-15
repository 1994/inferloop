//! The `qwen4exp` adapter: Qwen4 hyper-connections, Engram/PLE n-grams, fused GDN, and `MoE`.
use super::support::{architecture, mapped as map, spec as tensor};
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_ir::{PleNgram, TensorOp, Topology};
use infer_models::gguf::{MappedTensor, TensorSpec};
use infer_models::{PleHostTable, ValueTransform};

fn metadata() -> Metadata {
    let u = MetadataValue::U64;
    let tokens = ["a", "b", "c", "<|im_end|>"]
        .map(|token| MetadataValue::String(token.into()))
        .to_vec();
    Metadata::from_entries(
        [
            (
                "general.architecture",
                MetadataValue::String("qwen4exp".into()),
            ),
            ("qwen4exp.block_count", u(5)),
            ("qwen4exp.nextn_predict_layers", u(1)),
            ("qwen4exp.context_length", u(8192)),
            ("qwen4exp.embedding_length", u(64)),
            ("qwen4exp.feed_forward_length", u(128)),
            ("qwen4exp.attention.head_count", u(4)),
            ("qwen4exp.attention.head_count_kv", u(2)),
            ("qwen4exp.attention.key_length", u(32)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                MetadataValue::F32(1e-6),
            ),
            ("qwen4exp.rope.freq_base", MetadataValue::F32(10_000.0)),
            ("qwen4exp.rope.dimension_count", u(8)),
            (
                "qwen4exp.rope.dimension_sections",
                MetadataValue::Array(vec![u(2), u(1), u(1), u(0)]),
            ),
            ("qwen4exp.full_attention_interval", u(4)),
            ("qwen4exp.ssm.conv_kernel", u(4)),
            ("qwen4exp.ssm.state_size", u(16)),
            ("qwen4exp.ssm.group_count", u(2)),
            ("qwen4exp.ssm.time_step_rank", u(4)),
            ("qwen4exp.ssm.inner_size", u(64)),
            ("qwen4exp.expert_count", u(8)),
            ("qwen4exp.expert_used_count", u(2)),
            ("qwen4exp.expert_feed_forward_length", u(32)),
            ("qwen4exp.expert_shared_feed_forward_length", u(32)),
            ("qwen4exp.hyper_connection.count", u(4)),
            ("qwen4exp.hyper_connection.low_rank", u(16)),
            (
                "qwen4exp.attention.compress_ratios",
                MetadataValue::Array(vec![u(0), u(0), u(0), u(4)]),
            ),
            ("qwen4exp.attention.indexer.top_k", u(2048)),
            ("qwen4exp.ple.layers", MetadataValue::Array(vec![u(1)])),
            ("qwen4exp.ple.ngram_size", u(3)),
            ("qwen4exp.ple.heads_per_ngram", u(2)),
            ("qwen4exp.embedding_length_per_layer_input", u(8)),
            ("qwen4exp.ple.conv_kernel", u(4)),
            ("qwen4exp.ple.eos_token_id", u(3)),
            (
                "qwen4exp.ple.layer_multipliers",
                MetadataValue::Array(vec![u(17), u(31), u(53)]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                MetadataValue::Array(vec![u(0), u(11), u(24), u(37)]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                MetadataValue::Array(vec![u(11), u(13), u(13), u(17)]),
            ),
            ("tokenizer.ggml.tokens", MetadataValue::Array(tokens)),
        ]
        .map(|(key, value)| (key.to_owned(), value)),
    )
}

fn spec(name: &str, shape: &[usize]) -> TensorSpec {
    tensor(name, shape, GgufType::F32)
}

fn mapped(name: &str, shape: &[usize]) -> Option<MappedTensor> {
    map(architecture("qwen4exp"), &metadata(), &spec(name, shape))
}

#[test]
fn maps_hyper_connection_ple_gdn_and_moe_tensors() {
    let norm = mapped("blk.0.hc_attn_norm.weight", &[256]).unwrap();
    assert_eq!(
        norm.slot,
        "model.language_model.layers.0.hc_attn.norm.weight"
    );
    assert_eq!(norm.transform, ValueTransform::Identity);
    let shexp = mapped("blk.0.ffn_gate_inp_shexp.weight", &[64]).unwrap();
    assert_eq!(
        shexp.slot,
        "model.language_model.layers.0.mlp.shared_expert_gate.weight"
    );
    assert_eq!(shexp.shape, Some(vec![1, 64]));
    let ssm_a = mapped("blk.0.ssm_a", &[4]).unwrap();
    assert_eq!(ssm_a.transform, ValueTransform::NegatedExp);
    let conv = mapped("blk.1.ple_conv1d.weight", &[256, 4]).unwrap();
    assert_eq!(conv.slot, "model.language_model.layers.1.ple.conv1d.weight");
    assert_eq!(
        mapped("blk.0.attn_qkv_gate.weight", &[192, 64])
            .unwrap()
            .slot,
        "model.language_model.layers.0.linear_attn.in_proj_qkv_z.weight"
    );
    assert_eq!(
        mapped("output_hc_down.weight", &[16, 256]).unwrap().slot,
        "model.language_model.output_hc.down.weight"
    );
    assert_eq!(
        mapped("per_layer_token_embd.weight", &[54, 8])
            .unwrap()
            .slot,
        "model.language_model.per_layer_token_embd.weight"
    );
}

#[test]
fn synthesized_config_imports_and_lowers_hyper_connection_graph() {
    let tensors = [
        spec("token_embd.weight", &[4, 64]),
        spec("output.weight", &[4, 64]),
    ];
    let config = architecture("qwen4exp")
        .config(&metadata(), &tensors, None)
        .unwrap();
    let provider = infer_model_providers::default_registry()
        .unwrap()
        .resolve(&config)
        .unwrap();
    let imported = provider.import(infer_core::ModelId::ONE, &config).unwrap();
    assert_eq!(imported.model.mixers.len(), 4);
    let Some(Topology::HyperConnection(hc)) = &imported.model.topology else {
        panic!("expected Topology::HyperConnection");
    };
    assert_eq!(hc.streams, 4);
    assert_eq!(hc.low_rank, 16);
    assert_eq!(hc.sparse_attention_budget, Some(2048));
    let ple = imported.model.ple.as_ref().expect("PLE config");
    assert_eq!(ple.layer, 1);
    assert_eq!(ple.width(), 32);
    let graph = provider.graph(&imported.model).unwrap();
    assert!(
        graph
            .nodes
            .iter()
            .any(|node| matches!(node.op, TensorOp::StreamBroadcast { streams: 4 }))
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|node| matches!(node.op, TensorOp::PleEmbed { width: 32 }))
    );
    assert!(
        graph
            .nodes
            .iter()
            .any(|node| matches!(node.op, TensorOp::DilatedConv { dilation: 3, .. }))
    );
}

#[test]
fn ple_ngram_hash_resets_at_eos_and_host_table_gathers_rows() {
    let ple = PleNgram {
        layer: 1,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 4,
        conv_kernel: 4,
        eos_token_id: 99,
        image_token_id: 99,
        layer_multipliers: vec![17, 31, 53],
        head_offsets: vec![0, 10, 20, 30],
        head_vocab_sizes: vec![10, 10, 10, 10],
    };
    let mut at_start = [0u32; 4];
    let mut after_eos = [0u32; 4];
    ple.row_indices(7, &[], &mut at_start);
    ple.row_indices(7, &[12, 99], &mut after_eos);
    assert_eq!(at_start, after_eos);
    let mut with_ctx = [0u32; 4];
    ple.row_indices(7, &[12, 5], &mut with_ctx);
    assert_ne!(at_start, with_ctx);
    let data: Vec<f32> = (0u16..40 * 4).map(f32::from).collect();
    let table = PleHostTable::from_f32(40, 4, data).unwrap();
    let mut gathered = vec![0.0f32; ple.width()];
    table
        .lookup_token(&ple, 7, &[12, 5], &mut gathered)
        .unwrap();
    for (head, &row) in with_ctx.iter().enumerate() {
        let base = f32::from(u16::try_from(row * 4).unwrap());
        assert_eq!(
            &gathered[head * 4..(head + 1) * 4],
            &[base, base + 1.0, base + 2.0, base + 3.0]
        );
    }
}
