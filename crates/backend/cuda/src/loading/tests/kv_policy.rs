use super::super::kv_policy::{KvReaders, automatic};
use crate::Arch;
use infer_core::{OpId, Result, TensorId};
use infer_cuda_kernels::contract::catalog::catalog;
use infer_ir::kernel_catalog::CellTarget;
use infer_ir::{
    DType, DataflowGraph, KvCacheEncoding, RelativeBias, SparseAttention, StateKind, TensorNode,
    TensorOp, TensorSpec, TensorStorage,
};
use infer_models::WeightEncoding;

fn graph_with_kv_reader(op: TensorOp) -> Result<DataflowGraph> {
    let kv = TensorId::new(1)?;
    Ok(DataflowGraph {
        tensors: vec![TensorSpec {
            id: kv,
            shape: vec![1, 128],
            dtype: DType::F32,
            storage: TensorStorage::State {
                layer: 0,
                kind: StateKind::AttentionKv,
            },
        }],
        nodes: vec![TensorNode {
            id: OpId::new(1)?,
            layer: Some(0),
            op,
            inputs: vec![],
            outputs: vec![],
            states: vec![kv],
        }],
        ..Default::default()
    })
}

fn attention(
    head_dim: usize,
    bias: Option<RelativeBias>,
    sinks: bool,
    bidirectional: bool,
    sparse: Option<SparseAttention>,
) -> TensorOp {
    TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim,
        window: None,
        bias,
        sinks,
        bidirectional,
        scale: None,
        sparse,
    }
}

fn block_index() -> SparseAttention {
    SparseAttention {
        query_heads: 4,
        kv_heads: 1,
        head_dim: 64,
        compress_ratio: 16,
        budget: 128,
        rotary_dim: 32,
        rope_theta: 10_000.0,
        norm_epsilon: 1e-6,
        norm_offset: 0.0,
    }
}

fn dense_attention(head_dim: usize) -> TensorOp {
    attention(head_dim, None, false, false, None)
}

fn readers<T>(graph: &DataflowGraph, ask: impl FnOnce(&KvReaders<'_>) -> T) -> Result<T> {
    Ok(ask(&KvReaders {
        graph,
        catalog: &catalog()?,
        target: &CellTarget::cuda_architecture(Arch::Sm120.capability()),
    }))
}

fn unserved_reader(graph: &DataflowGraph) -> Result<Option<&'static str>> {
    readers(graph, |readers| readers.unserved(KvCacheEncoding::NvFp4))
}

#[test]
fn dense_and_sparse_causal_heads_of_the_kernel_widths_are_served() -> Result<()> {
    for head_dim in [64, 128, 256] {
        let graph = graph_with_kv_reader(dense_attention(head_dim))?;
        assert_eq!(unserved_reader(&graph)?, None, "head_dim={head_dim}");
        let sparse = attention(head_dim, None, false, false, Some(block_index()));
        let graph = graph_with_kv_reader(sparse)?;
        assert_eq!(unserved_reader(&graph)?, None, "sparse head_dim={head_dim}");
    }
    Ok(())
}

#[test]
fn readers_without_an_nvfp4_kernel_are_named() -> Result<()> {
    // Nothing reads KV, so nothing is unserved.
    assert_eq!(unserved_reader(&DataflowGraph::default())?, None);

    for head_dim in [0, 32, 96, 192, 512] {
        let graph = graph_with_kv_reader(dense_attention(head_dim))?;
        assert!(
            unserved_reader(&graph)?.is_some(),
            "expected head_dim={head_dim} to be rejected"
        );
    }

    let biased = attention(
        128,
        Some(RelativeBias { rank: 1, extent: 8 }),
        false,
        false,
        None,
    );
    assert!(unserved_reader(&graph_with_kv_reader(biased)?)?.is_some());

    let sinks = attention(128, None, true, false, None);
    assert!(unserved_reader(&graph_with_kv_reader(sinks)?)?.is_some());

    let bidirectional = attention(128, None, false, true, None);
    assert!(unserved_reader(&graph_with_kv_reader(bidirectional)?)?.is_some());

    let narrow_sparse = attention(32, None, false, false, Some(block_index()));
    assert!(unserved_reader(&graph_with_kv_reader(narrow_sparse)?)?.is_some());

    let sparse_and_biased = attention(
        128,
        Some(RelativeBias { rank: 1, extent: 8 }),
        false,
        true,
        Some(block_index()),
    );
    assert_eq!(
        unserved_reader(&graph_with_kv_reader(sparse_and_biased)?)?,
        Some("biased or sink attention declares no kernel for it")
    );

    let sparse_and_bidir = attention(128, None, false, true, Some(block_index()));
    assert_eq!(
        unserved_reader(&graph_with_kv_reader(sparse_and_bidir)?)?,
        Some("bidirectional attention declares no kernel for it")
    );

    assert!(unserved_reader(&graph_with_kv_reader(TensorOp::Linear)?)?.is_some());
    Ok(())
}

#[test]
fn the_default_encoding_follows_the_stored_weights() -> Result<()> {
    let served = graph_with_kv_reader(dense_attention(128))?;
    let wide = graph_with_kv_reader(dense_attention(512))?;
    let sinks = graph_with_kv_reader(attention(128, None, true, false, None))?;
    let fallback = KvCacheEncoding::Bf16;
    let nvfp4 = [
        WeightEncoding::Fp8Block,
        WeightEncoding::Float,
        WeightEncoding::Nvfp4,
    ];
    let fp8 = [WeightEncoding::Float, WeightEncoding::Fp8Channel];
    let float = [WeightEncoding::Float];
    for (weights, graph, expected) in [
        // One NVFP4 weight among wider ones is enough: mixed checkpoints keep some layers in FP8.
        (nvfp4.as_slice(), &served, KvCacheEncoding::NvFp4),
        (&nvfp4, &wide, KvCacheEncoding::Fp8E4m3),
        (&nvfp4, &sinks, fallback),
        (&fp8, &served, KvCacheEncoding::Fp8E4m3),
        (&fp8, &sinks, fallback),
        (&float, &served, fallback),
    ] {
        let chosen = readers(graph, |readers| {
            automatic(weights.iter().copied(), readers, fallback)
        })?;
        assert_eq!(chosen, expected, "{weights:?}");
    }
    Ok(())
}
