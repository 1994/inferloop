use super::super::features::*;
use crate::decoder::lower;
use crate::hyper_connection;
use infer_ir::{
    BackboneKind, FeedForward, Head, HyperConnection, Mixer, Modality, ModelIr, PleNgram,
    PositionSpec, Rotary, Topology,
};
use infer_ir::{DataflowGraph, TensorOp, TensorStorage};

fn model(layers: usize) -> ModelIr {
    ModelIr {
        id: infer_core::ModelId::ONE,
        backbone: BackboneKind::Decoder,
        vocab_size: 32,
        hidden_size: 8,
        embedding_dim: None,
        default_pooling: None,
        max_sequence: 64,
        mixers: vec![
            Mixer::Attention {
                query_heads: 2,
                kv_heads: 1,
                head_dim: 4,
                sliding_window: None,
                output_gate: false,
                qk_norm: false,
                sparse_indexer: None,
            };
            layers
        ],
        feed_forward: FeedForward::Dense { intermediate: 16 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: vec![],
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
        state: vec![],
        tied_embeddings: false,
        media_features: 0,
        topology: None,
        ple: None,
    }
}

fn last_of_layer(graph: &DataflowGraph, layer: usize) -> usize {
    graph
        .nodes
        .iter()
        .rposition(|node| node.layer == Some(layer) && node.op == TensorOp::Add)
        .unwrap()
}

#[test]
fn each_tap_projects_the_residual_its_layer_returns() {
    let mut graph = lower(&model(4)).unwrap();
    let streams: Vec<_> = [1, 3]
        .iter()
        .map(|&layer| graph.nodes[last_of_layer(&graph, layer)].outputs[0])
        .collect();
    attach_tap_projection(&mut graph, &[1, 3], 8).unwrap();
    graph.validate().unwrap();
    let projections: Vec<_> = graph
        .nodes
        .iter()
        .filter(|node| {
            node.op == TensorOp::Linear
                && graph.tensors.iter().any(|tensor| {
                    tensor.id == node.inputs[1]
                        && matches!(&tensor.storage, TensorStorage::Weight { slot } if slot.starts_with("draft.fc."))
                })
        })
        .collect();
    assert_eq!(projections.len(), 2);
    for (projection, stream) in projections.iter().zip(&streams) {
        assert_eq!(projection.inputs[0], *stream);
    }
    // The second tap's sum is the graph result, and it adds the first tap's projection.
    let features = graph.features.unwrap();
    let total = graph
        .nodes
        .iter()
        .find(|node| node.outputs == [features])
        .unwrap();
    assert_eq!(total.op, TensorOp::Add);
    assert_eq!(
        total.inputs,
        vec![projections[0].outputs[0], projections[1].outputs[0]]
    );
}

#[test]
fn features_stay_alive_until_the_graph_returns() {
    let mut graph = lower(&model(3)).unwrap();
    attach_tap_projection(&mut graph, &[0], 8).unwrap();
    let features = graph.features.unwrap();
    let lifetime = graph
        .lifetimes
        .iter()
        .find(|lifetime| lifetime.tensor == features)
        .unwrap();
    assert_eq!(lifetime.last_node, graph.nodes.len());
}

#[test]
fn invalid_taps_are_rejected() {
    let base = lower(&model(3)).unwrap();
    for taps in [vec![], vec![2, 1], vec![1, 1], vec![3]] {
        let mut graph = base.clone();
        assert!(
            attach_tap_projection(&mut graph, &taps, 8).is_err(),
            "{taps:?}"
        );
    }
    let mut graph = base.clone();
    assert!(attach_tap_projection(&mut graph, &[1], 16).is_err());
    let mut graph = base;
    attach_tap_projection(&mut graph, &[1], 8).unwrap();
    assert!(attach_tap_projection(&mut graph, &[2], 8).is_err());
}

#[test]
fn media_features_follow_their_leading_layers_in_order() {
    let mut with_media = model(4);
    with_media.media_features = 2;
    let graph = lower(&with_media).unwrap();
    let features: Vec<_> = graph
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(position, node)| match node.op {
            TensorOp::MediaFeature { index } => Some((position, index, node.layer)),
            _ => None,
        })
        .collect();
    assert_eq!(graph.media_features(), 2);
    for &(position, index, layer) in &features {
        assert_eq!(layer, Some(index));
        // Each feature is added to the stream its layer's last residual returns.
        assert_eq!(position, last_of_layer(&graph, index) + 1);
        assert_eq!(
            graph.nodes[position].inputs,
            graph.nodes[position - 1].outputs
        );
    }
    assert_eq!(features.len(), 2);
    assert_eq!(lower(&model(4)).unwrap().media_features(), 0);
}

#[test]
fn media_features_beyond_the_layers_or_out_of_order_are_rejected() {
    let mut too_many = model(2);
    too_many.media_features = 3;
    assert!(lower(&too_many).is_err());
    let mut with_media = model(3);
    with_media.media_features = 2;
    let mut graph = lower(&with_media).unwrap();
    for node in &mut graph.nodes {
        if let TensorOp::MediaFeature { index } = &mut node.op {
            *index = 1 - *index;
        }
    }
    assert!(graph.validate().is_err());
}

#[test]
fn a_tap_reads_the_stream_after_its_media_feature() {
    let mut with_media = model(4);
    with_media.media_features = 2;
    let mut graph = lower(&with_media).unwrap();
    let returned = graph
        .nodes
        .iter()
        .rfind(|node| node.layer == Some(1))
        .map(|node| node.outputs[0])
        .unwrap();
    attach_tap_projection(&mut graph, &[1, 3], 8).unwrap();
    graph.validate().unwrap();
    assert!(
        graph
            .nodes
            .iter()
            .any(|node| node.op == TensorOp::Linear && node.inputs[0] == returned)
    );
}

#[test]
fn hyper_connection_tap_averages_parallel_streams_before_projecting() {
    let mut hc = model(3);
    hc.topology = Some(Topology::HyperConnection(HyperConnection {
        streams: 4,
        low_rank: 4,
        fused_down_inject: true,
        fused_linear_projections: true,
        sparse_attention_budget: None,
    }));
    let mut graph = hyper_connection::lower(&hc).unwrap();
    let scatter = graph
        .nodes
        .iter()
        .rfind(|node| node.layer == Some(1))
        .unwrap()
        .outputs[0];
    attach_tap_projection(&mut graph, &[1, 2], 8).unwrap();
    graph.validate().unwrap();
    let split = graph
        .nodes
        .iter()
        .find(|node| {
            node.layer == Some(1)
                && matches!(&node.op, TensorOp::Split { widths, heads: 1 } if widths == &[8, 8, 8, 8])
                && node.inputs == [scatter]
        })
        .expect("hyper-connection tap splits parallel streams");
    assert_eq!(split.outputs.len(), 4);
    let scale = graph
        .nodes
        .iter()
        .rfind(|node| {
            node.layer == Some(1)
                && matches!(node.op, TensorOp::ScaleConst { scale } if (scale - 0.25).abs() < 1e-6)
        })
        .expect("hyper-connection tap averages parallel streams");
    assert!(graph.nodes.iter().any(|node| node.layer == Some(1)
        && node.op == TensorOp::Linear
        && node.inputs[0] == scale.outputs[0]));
    let features = graph.features.unwrap();
    let lifetime = graph
        .lifetimes
        .iter()
        .find(|lifetime| lifetime.tensor == features)
        .unwrap();
    assert_eq!(lifetime.last_node, graph.nodes.len());
}

#[test]
fn standard_decoder_lowers_standalone_ple_without_hyper_connection() {
    let mut decoder = model(3);
    decoder.ple = Some(PleNgram {
        layer: 1,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 4,
        conv_kernel: 4,
        eos_token_id: 1,
        image_token_id: 2,
        layer_multipliers: vec![17, 31, 53],
        head_offsets: vec![0, 5, 10, 15],
        head_vocab_sizes: vec![5, 5, 5, 5],
    });
    let graph = lower(&decoder).unwrap();
    graph.validate().unwrap();
    assert!(
        graph
            .nodes
            .iter()
            .any(|node| matches!(node.op, TensorOp::PleEmbed { width: 16 }))
    );
    assert!(graph.nodes.iter().any(|node| {
        node.layer == Some(1)
            && matches!(
                node.op,
                TensorOp::PleGate {
                    streams: 1,
                    hidden: 8
                }
            )
    }));
    assert!(graph.nodes.iter().any(|node| {
        node.layer == Some(1)
            && matches!(
                node.op,
                TensorOp::DilatedConv {
                    channels: 8,
                    kernel: 4,
                    dilation: 3
                }
            )
    }));
    assert!(
        !graph
            .nodes
            .iter()
            .any(|node| matches!(node.op, TensorOp::GroupedRmsNorm { .. }))
    );
}
