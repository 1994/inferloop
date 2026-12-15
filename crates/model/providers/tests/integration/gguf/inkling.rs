//! The `inkling2_loop` adapter: llama.cpp's Inkling 2 layout mapped back to the checkpoint's.
use super::support::{architecture, mapped as map, spec as tensor};
use infer_core::{ErrorCode, ModelId};
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_ir::{GateUpRows, MessageQueries, Topology};
use infer_model_providers::default_registry;
use infer_models::ValueTransform;
use infer_models::gguf::{MappedTensor, TensorSpec};

/// A two-block model with a loop over the second block; layers 2 and 5 are global.
fn metadata() -> Metadata {
    let u = MetadataValue::U64;
    let f = MetadataValue::F32;
    let per_layer = |value| MetadataValue::Array(vec![u(value); 6]);
    let sliding = [true, true, false, true, true, false]
        .map(MetadataValue::Bool)
        .to_vec();
    Metadata::from_entries(
        [
            (
                "general.architecture",
                MetadataValue::String("inkling2_loop".into()),
            ),
            ("inkling2_loop.block_count", u(6)),
            ("inkling2_loop.context_length", u(4096)),
            ("inkling2_loop.embedding_length", u(64)),
            ("inkling2_loop.vocab_size", u(160)),
            ("inkling2_loop.vocab_size_unpadded", u(150)),
            ("inkling2_loop.attention.head_count", per_layer(4)),
            ("inkling2_loop.attention.head_count_kv", per_layer(2)),
            ("inkling2_loop.attention.key_length", u(16)),
            ("inkling2_loop.attention.key_length_swa", u(16)),
            ("inkling2_loop.attention.sliding_window", u(8)),
            (
                "inkling2_loop.attention.sliding_window_pattern",
                MetadataValue::Array(sliding),
            ),
            ("inkling2_loop.attention.relative_extent", u(8)),
            ("inkling2_loop.attention.relative_length", u(4)),
            ("inkling2_loop.attention.layer_norm_rms_epsilon", f(1e-6)),
            ("inkling2_loop.attention.qk_clip", f(22.6)),
            ("inkling2_loop.attention.relative_clip", f(8.0)),
            ("inkling2_loop.attention.log_scale_alpha", f(0.1)),
            // llama.cpp stores the floor as an integer.
            ("inkling2_loop.attention.log_scale_floor", u(8192)),
            ("inkling2_loop.activation.situ_beta", f(4.0)),
            ("inkling2_loop.activation.situ_linear_beta", f(25.0)),
            ("inkling2_loop.final_logit_softcapping", f(30.0)),
            ("inkling2_loop.expert_weights_scale", f(8.0)),
            ("inkling2_loop.shortconv.l_cache", u(4)),
            ("inkling2_loop.attn_res.block_size", u(3)),
            ("inkling2_loop.expert_count", u(8)),
            ("inkling2_loop.expert_used_count", u(2)),
            ("inkling2_loop.expert_feed_forward_length", u(32)),
            ("inkling2_loop.loop.start", u(3)),
            ("inkling2_loop.loop.end", u(6)),
            ("inkling2_loop.loop.count", u(2)),
            ("inkling2_loop.loop.gate_rank", u(8)),
            ("inkling2_loop.loop.varying", MetadataValue::Bool(false)),
        ]
        .map(|(key, value)| (key.to_owned(), value)),
    )
}

fn spec(name: &str, shape: &[usize]) -> TensorSpec {
    tensor(name, shape, GgufType::F32)
}

fn mapped(name: &str, shape: &[usize]) -> Option<MappedTensor> {
    map(
        architecture("inkling2_loop"),
        &metadata(),
        &spec(name, shape),
    )
}

#[test]
fn the_synthesized_configuration_imports_with_the_gguf_layouts() {
    let config = architecture("inkling2_loop")
        .config(&metadata(), &[], None)
        .unwrap();
    let provider = default_registry().unwrap().resolve(&config).unwrap();
    let imported = provider.import(ModelId::ONE, &config).unwrap();
    let model = &imported.model;
    // Three leading layers, two passes over the last three.
    assert_eq!(model.mixers.len(), 9);
    assert_eq!(model.vocab_size, 150);
    let Some(Topology::BlockResidual(topology)) = &model.topology else {
        panic!("block-residual topology");
    };
    assert_eq!(topology.gate_up_rows, GateUpRows::Halves);
    assert_eq!(topology.message_queries, MessageQueries::PerLayer);
    assert!((topology.log_scale.floor - 8192.0).abs() < f32::EPSILON);
    // The graph reads the per-layer message queries the file stores.
    let graph = provider.graph(model).unwrap();
    assert!(graph.tensors.iter().any(|tensor| matches!(
        &tensor.storage,
        infer_ir::TensorStorage::Weight { slot } if slot == "layers.4.message_queries"
    )));
}

#[test]
fn renamed_tensors_map_to_the_checkpoint_names() {
    let named = |slot: &str| Some(MappedTensor::named(format!("model.llm.{slot}")));
    assert_eq!(
        mapped("token_embd.weight", &[160, 64]),
        named("embed.weight")
    );
    assert_eq!(mapped("output.weight", &[160, 64]), named("unembed.weight"));
    assert_eq!(
        mapped("blk.1.attn_q.weight", &[64, 64]),
        named("layers.1.attn.wq_du.weight")
    );
    assert_eq!(
        mapped("blk.2.ffn_gate_up_exps.weight", &[8, 64, 64]),
        named("layers.2.mlp.experts.w13_weight")
    );
    assert_eq!(
        mapped("blk.2.exp_probs_b.bias", &[8]),
        named("layers.2.mlp.gate.bias")
    );
    // Layer `i`'s attention input query is stored at `i - 1` in the checkpoint.
    assert_eq!(
        mapped("blk.2.attn_res_query.weight", &[3, 64]),
        named("attn_res.attn_queries.1")
    );
    assert_eq!(
        mapped("blk.4.loop_q_ctrl_down.weight", &[8, 128]),
        named("layers.4.controllers.attn.down_weight")
    );
    assert_eq!(
        mapped("blk.4.loop_ffn_ctrl_gain.weight", &[64, 8]),
        named("layers.4.controllers.mlp.gain_weight")
    );
    assert_eq!(mapped("blk.4.loop_x_ctrl_gain.weight", &[64, 8]), None);
    assert_eq!(mapped("blk.1.unknown.weight", &[64]), None);
}

#[test]
fn transposed_layouts_are_undone_on_read() {
    let prefix = "model.llm.layers";
    // The bias bank is stored `[extent, rank]`.
    assert_eq!(
        mapped("blk.0.attn_rel_bias.weight", &[8, 4]),
        Some(
            MappedTensor::named(format!("{prefix}.0.attn.rel_logits_proj.proj"))
                .transformed(ValueTransform::Transposed {
                    rows: 4,
                    columns: 8
                })
                .reshaped(vec![4, 8])
        )
    );
    // A sliding layer's key convolution is the checkpoint's `[channels, 1, kernel]` weight...
    assert_eq!(
        mapped("blk.1.attn_k_conv.weight", &[32, 4]),
        Some(
            MappedTensor::named(format!("{prefix}.1.attn.k_sconv.weight")).reshaped(vec![32, 1, 4])
        )
    );
    // ...and a global layer's is the static taps of its dynamic convolution, flipped back.
    assert_eq!(
        mapped("blk.2.attn_v_conv.weight", &[32, 4]),
        Some(
            MappedTensor::named(format!("{prefix}.2.attn.v_sconv.static_w"))
                .transformed(ValueTransform::FlippedTransposed {
                    rows: 4,
                    columns: 32
                })
                .reshaped(vec![4, 32])
        )
    );
}

#[test]
fn validation_requires_the_sliding_pattern_to_cover_every_layer() {
    let adapter = architecture("inkling2_loop");
    adapter.validate(&metadata(), &[]).unwrap();
    let mut entries: Vec<_> = metadata()
        .keys()
        .map(|key| (key.to_owned(), metadata().get(key).cloned().unwrap()))
        .collect();
    for (key, value) in &mut entries {
        if key == "inkling2_loop.attention.sliding_window_pattern" {
            *value = MetadataValue::Array(vec![MetadataValue::Bool(true); 5]);
        }
    }
    let short = Metadata::from_entries(entries);
    let error = adapter.validate(&short, &[]).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidInput);
}
