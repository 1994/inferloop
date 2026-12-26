//! Physical per-sequence state of a resident program, compiled into the shared [`StateRecipe`].
//! The slot pool sizes its pages from it and admission prices from it.
use crate::constants::KV_BLOCK_TOKENS;
use crate::resident::{ProgramWeights, spec_profile};
use infer_core::Result;
use infer_cuda_kernels::contract::QSA_RAW_RING_SLOTS;
use infer_ir::{DataflowGraph, ModelIr, StateRecipe, StateRecipeOptions, StorageUnit, TensorSpec};

/// Stored width of a non-KV state tensor in the CUDA program.
const fn state_width(weights: &ProgramWeights, spec: &TensorSpec) -> usize {
    spec_profile(spec, weights).element_bytes()
}

/// Storage unit of an attention KV tensor in the CUDA program.
fn kv_width(weights: &ProgramWeights, spec: &TensorSpec) -> StorageUnit {
    if weights.kv_scales.contains_key(&spec.id) {
        weights.kv_element.encoding().storage_unit()
    } else {
        StorageUnit::scalar(size_of::<f32>())
    }
}

/// Compile the target recipe: graph tensors, paged KV, and the sparse-index raw ring.
///
/// CUDA owns readout, token, page-table and host-mirror storage outside the recipe, so the
/// auxiliary regions stay absent and the recipe describes only physical per-sequence state.
pub fn compile_state_recipe(
    model: &ModelIr,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<StateRecipe> {
    StateRecipe::compile_with(
        model,
        graph,
        KV_BLOCK_TOKENS,
        |spec| state_width(weights, spec),
        |spec| kv_width(weights, spec),
        StateRecipeOptions {
            auxiliary: false,
            element_bytes: 0,
            probes: false,
            lease_bytes: 0,
            sparse_ring_rows: Some(QSA_RAW_RING_SLOTS),
        },
    )
}

/// Compile a state-tensor recipe for graphs quoted without a loaded model.
pub fn tensor_state_recipe(graph: &DataflowGraph, weights: &ProgramWeights) -> Result<StateRecipe> {
    StateRecipe::compile_tensors(
        graph,
        KV_BLOCK_TOKENS,
        1,
        |spec| state_width(weights, spec),
        |spec| kv_width(weights, spec),
        Some(QSA_RAW_RING_SLOTS),
    )
}

/// A recipe for a backend path that has no per-sequence resident state.
pub fn empty_state_recipe(model: &ModelIr) -> Result<StateRecipe> {
    StateRecipe::compile_tensors(
        &DataflowGraph::default(),
        KV_BLOCK_TOKENS,
        model.max_sequence.max(1),
        |_| size_of::<f32>(),
        |_| StorageUnit::scalar(size_of::<f32>()),
        None,
    )
}

/// One KV block's bytes over the graph's attention and sparse-index states: `columns` per
/// position (keys and values) plus `(KV_BLOCK_TOKENS / compress_ratio) * idx_dim` BF16 pooled
/// index keys per sparse layer.
pub fn kv_block_bytes(graph: &DataflowGraph, weights: &ProgramWeights) -> Result<u64> {
    tensor_state_recipe(graph, weights)?.kv_block_bytes()
}
