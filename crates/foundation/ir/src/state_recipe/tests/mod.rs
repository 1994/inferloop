use super::*;
use infer_core::{Error, Result};
fn recipe() -> StateRecipe {
    StateRecipe {
        block_size: 16,
        max_tokens: 64,
        regions: vec![
            StateRegion {
                kind: StateRegionKind::Tensor {
                    tensor: TensorId::ONE,
                    kind: StateKind::AttentionKv,
                },
                memory: StateMemory::KvBlock,
                extent: StateExtent::Fixed(16 * 8 * 2),
                element_bytes: 2,
                reset: StateReset::ReleaseLease,
            },
            StateRegion {
                kind: StateRegionKind::Tensor {
                    tensor: TensorId::ONE,
                    kind: StateKind::LinearAttention,
                },
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Fixed(256),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::Hidden,
                memory: StateMemory::DevicePrivate,
                extent: StateExtent::Hidden(32),
                element_bytes: 4,
                reset: StateReset::Zero,
            },
            StateRegion {
                kind: StateRegionKind::PageTable,
                memory: StateMemory::HostMirror,
                extent: StateExtent::Pages,
                element_bytes: 4,
                reset: StateReset::InvalidPage,
            },
        ],
    }
}
#[test]
fn kv_blocks_and_recurrent_state_are_distinct_from_readout_and_host_mirrors() -> Result<()> {
    let recipe = recipe();
    let full = recipe.layout(33, OutputReadout::Full)?;
    let logits = recipe.layout(33, OutputReadout::Logits)?;
    assert_eq!(
        (full.max_pages, full.kv_block_bytes, full.host_bytes),
        (3, 512, 12)
    );
    assert_eq!(full.private_bytes, 1024 + 33 * 32 * 4);
    assert_eq!(logits.private_bytes, 1024 + 32 * 4);
    let mut end = 0;
    recipe.visit(33, OutputReadout::Full, |region| {
        if region.region.memory == StateMemory::DevicePrivate {
            assert_eq!(region.offset, end);
            end += region.bytes;
        }
        Ok(())
    })?;
    assert_eq!(end, full.private_bytes);
    Ok(())
}
#[test]
fn recipe_rejects_invalid_capacity_and_arithmetic_overflow() {
    let mut recipe = recipe();
    assert!(recipe.layout(0, OutputReadout::Full).is_err());
    assert!(recipe.layout(65, OutputReadout::Full).is_err());
    recipe.regions[1].extent = StateExtent::Tokens(usize::MAX);
    assert!(recipe.layout(2, OutputReadout::Full).is_err());
    recipe.block_size = 0;
    assert!(recipe.layout(1, OutputReadout::Full).is_err());
    assert!(recipe.kv_block_bytes().is_err());
}
#[test]
fn visitor_propagates_physical_allocation_failure() {
    assert!(
        recipe()
            .visit(1, OutputReadout::Full, |_| Err(Error::invalid(
                "allocation failure"
            )))
            .is_err()
    );
}
use crate::{
    BackboneKind, DType, DataflowGraph, FeedForward, Head, KvCacheEncoding, Modality, ModelIr,
    PositionSpec, StateKind, StorageUnit, TensorSpec, TensorStorage,
};
use infer_core::ModelId;

fn fixture_model() -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Hybrid,
        vocab_size: 64,
        hidden_size: 32,
        max_sequence: 128,
        mixers: Vec::new(),
        feed_forward: FeedForward::Dense { intermediate: 64 },
        position: PositionSpec::Relative { relative_extent: 0 },
        norm_epsilon: 1e-6,
        norm_weight_offset: 1.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text],
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    }
}

fn fixture_graph() -> Result<DataflowGraph> {
    let mut graph = DataflowGraph::default();
    for (index, shape, kind) in [
        (1, vec![2, 32], StateKind::AttentionKv),
        (2, vec![4, 3], StateKind::Conv),
        (3, vec![2, 2], StateKind::LinearAttention),
        (4, vec![2, 4], StateKind::SparseIndex),
    ] {
        graph.tensors.push(TensorSpec {
            id: TensorId::new(index)?,
            shape,
            dtype: DType::F32,
            storage: TensorStorage::State { layer: 0, kind },
        });
    }
    Ok(graph)
}

#[test]
fn compile_with_sizes_each_tensor_kind_and_skips_auxiliary_state() -> Result<()> {
    let recipe = StateRecipe::compile_with(
        &fixture_model(),
        &fixture_graph()?,
        16,
        |_| 2,
        |_| StorageUnit::scalar(1),
        StateRecipeOptions {
            auxiliary: false,
            element_bytes: 0,
            probes: false,
            lease_bytes: 0,
            sparse_ring_rows: Some(8),
        },
    )?;
    assert_eq!(recipe.regions.len(), 5);
    assert_eq!(recipe.kv_block_bytes()?, 1024 + 64);
    let layout = recipe.layout(64, OutputReadout::Full)?;
    assert_eq!(layout.host_bytes, 0);
    assert_eq!(layout.private_bytes, 16 + 8 + 64);
    assert_eq!(layout.kv_block_bytes, 1024 + 64);
    assert_eq!(layout.max_pages, 4);
    let tensor_only = StateRecipe::compile_tensors(
        &fixture_graph()?,
        16,
        128,
        |_| 2,
        |_| StorageUnit::scalar(1),
        Some(8),
    )?;
    assert_eq!(tensor_only, recipe);
    assert!(
        StateRecipe::compile_tensors(
            &fixture_graph()?,
            16,
            128,
            |_| 2,
            |_| StorageUnit::scalar(1),
            Some(0)
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn nvfp4_kv_pages_are_priced_in_whole_blocks() -> Result<()> {
    let nvfp4 = KvCacheEncoding::NvFp4.storage_unit();
    let recipe = StateRecipe::compile_tensors(&fixture_graph()?, 16, 128, |_| 2, |_| nvfp4, None)?;
    // Keys and values of 16 rows of 32 values: 64 blocks of 9 bytes, plus the sparse index.
    assert_eq!(recipe.kv_block_bytes()?, 576 + 64);
    Ok(())
}

#[test]
fn uniform_compile_with_matches_compile() -> Result<()> {
    let model = fixture_model();
    let graph = fixture_graph()?;
    let compiled = StateRecipe::compile(&model, &graph, 16, 2, 1, true, 4)?;
    let explicit = StateRecipe::compile_with(
        &model,
        &graph,
        16,
        |_| 2,
        |_| StorageUnit::scalar(1),
        StateRecipeOptions {
            auxiliary: true,
            element_bytes: 2,
            probes: true,
            lease_bytes: 4,
            sparse_ring_rows: None,
        },
    )?;
    assert_eq!(compiled, explicit);
    Ok(())
}
